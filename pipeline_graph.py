# Portions of this code are adapted from a project originally developed by Two Sigma Open Source, LLC,
# which is licensed under the Apache License, Version 2.0.
# 
# The original license and copyright notice are preserved below as required:
#
# Copyright 2024 Two Sigma Open Source, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from typing import List, Optional
from abc import ABCMeta, abstractmethod
import pandas as pd
import numpy as np
from collections import defaultdict
import ray
import pickle
import os
import ast
import json
import re
import time
import pandas as pd
import random
from openai import OpenAI
import types
from prompts.prompt_col_to_dataset_sem_type import col_to_dataset_sem_type_prompt
from prompts.prompt_sem_types_to_general_sem_type import sem_types_to_general_sem_type_prompt
from prompts.prompt_cross_type_cast import cross_type_cast_prompt
from prompts.prompt_product_batch_to_pfst import product_generate_pfst_prompt
from prompts.prompt_col_to_semantic_meaning import col_to_semantic_meaning_prompt
from prompt_utils import get_model, count_tokens_in_request
from code_parsing import (
    extract_class_and_mapping_dicts_from_str,
    run_per_col,
    build_general_types,
    add_cross_type_casts,
    clean_and_standardize_class_defs,
    materialize_flattened_per_col,
    extract_class_defs_via_mapping,
    parse_to_col,
    prepare_prompt_batches,
    split_large_cluster_by_semantic_type,
    get_input_data_for_grouped_semantic_types
)
from graph_construction import (
    build_leaves,
    merge_common_names_across_products,
    get_root_nodes,
    get_matches_per_gen_type,
    pickle_graph,
    get_nodes_by_node_type,
    NodeType,
    get_downstream_columns,
    clean_disconnected_nodes,
    print_graph_summary,
    clean_graph
)
from util import get_col_summary, df_reader, df_reader_v2
from ray_cmds import code_compiling_func, Params, KeyValueStore, text_generation_func
import time
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer


def get_avg_num_tokens_in_col_to_dataset_prompt(data_df):
    """
    Get Average Number of Tokens for the Col -> T-FST Prompt

    :param data_df: input dataframe
    :return: avg token count
    """
    p_tokens = []
    for ix, row in data_df.iterrows():
        prompt = col_to_dataset_sem_type_prompt(row.data_product + '/' + row.file_name, row.str_col_summary)
        p_tokens.append(count_tokens_in_request(get_model(), prompt))
    print(f'Avg number of tokens in prompt: {np.array(p_tokens).mean()}')


def get_avg_num_tokens_pfst_to_gfst_prompt(g, root_to_pfsts):
    """
    Get Average Number of TOkens for the (P-FST/T-FST -> G-FST)

    :param g: networkx dag of graph (which is a tree) up until G-FST generation
    :param root_to_pfsts: mapping from G-FST name to matching P-FST/T-FST names
    :return:
    """
    p_tokens = []
    for top_name, matching_roots in root_to_pfsts.items():
        ex_prompt = sem_types_to_general_sem_type_prompt([g.nodes[n]['str_class_def'] for n in matching_roots])
        p_tokens.append(count_tokens_in_request(get_model(), ex_prompt))
    print(f'Avg number of tokens in prompt: {np.array(p_tokens).mean()}')


class CreateGraph(metaclass=ABCMeta):
    def __init__(self, data_type, use_faster=True, run_id=None):
        self.data_type = data_type
        self.use_faster = use_faster

        self.table_dir = f'assets/{data_type}/tables'
        self.run_id = run_id
        self.data_store_dir = f'assets/{data_type}/graph/{data_type}{"_faster" if use_faster else "_fstogen"}{f"_{run_id}" if run_id else ""}'
        
        if not os.path.exists(self.data_store_dir):
            os.makedirs(self.data_store_dir)

        self.dataset_df_name = f'assets/{data_type}/{data_type}_dataset_data_df.csv'

        self.semantic_meaning_data_name = f'{self.data_store_dir}/{data_type}_dataset_data_df_semantic_meaning.csv'
        self.semantic_meaning_llm_params = Params(MAX_TOKENS=3000, USE_CACHE=True, USE_LARGE=False)

        self.pfst_data_name = f'{self.data_store_dir}/{data_type}_pfst.csv'
        self.pfst_llm_params = Params(MAX_TOKENS=8000, USE_CACHE=True, USE_LARGE=False)

        self.tfst_data_name = f'{self.data_store_dir}/{data_type}_tfst_extraction.csv'
        self.tfst_llm_params = Params(MAX_TOKENS=6000, USE_CACHE=True, USE_LARGE=False)

        self.gfst_data_name = f'{self.data_store_dir}/{data_type}_gfst_extraction.csv'
        self.gfst_llm_params = Params(MAX_TOKENS=2000, USE_CACHE=True)
        
        self.crosstypecast_data_name = f'{self.data_store_dir}/{data_type}_crosstypecasts_extraction.csv'
        self.crosstypecast_llm_params = Params(MAX_TOKENS=5000, USE_CACHE=False)

        self.graph_name = f'{self.data_store_dir}/{data_type}_graph{"_faster" if use_faster else "_fstogen"}.pkl'
        
        self.key_value_store_name = f'{self.data_store_dir}/kv_store.pkl'
        self.force_gen_types = False
        self.use_close_matches_cross_type_cast = False

        self.kv_actor = self.get_kv_store_actor()
        
        self.total_tokens = defaultdict(int)
        self.api_calls = defaultdict(int)
        self.stats_path = f'assets/graph_stats.csv'
        os.makedirs('assets', exist_ok=True)

    def log_stats(self, elapsed_time):
        """
        Log performance stats to stats_df and save to disk, ensuring uniqueness based on (data_type, run_id, mode).
        """
        new_row = {
            "data_type": self.data_type,
            "run_id": 0 if not self.run_id else self.run_id,
            "mode": "faster" if self.use_faster else "fstogen",
            "time": elapsed_time,
            "api_calls_total": sum(self.api_calls.values()),
            "tfst_calls": self.api_calls["tfst_call"],
            "pfst_calls": self.api_calls["pfst_call"],
            "gfst_calls": self.api_calls["gfst_call"],
            "cross_type_calls": self.api_calls["cross_type_call"],
            "semantic_meaning_calls": self.api_calls["semantic_meaning_call"],
            "tfst_tokens": self.total_tokens["tfst_call"],
            "pfst_tokens": self.total_tokens["pfst_call"],
            "gfst_tokens": self.total_tokens["gfst_call"],
            "cross_type_tokens": self.total_tokens["cross_type_call"],
            "semantic_meaning_tokens": self.total_tokens["semantic_meaning_call"],
        }

        key_cols = ["data_type", "run_id", "mode"]

        if os.path.exists(self.stats_path):
            stats_df = pd.read_csv(self.stats_path)
        else:
            stats_df = pd.DataFrame(columns=list(new_row.keys()))

        # Remove existing rows with same keys
        match = (
            (stats_df["data_type"] == new_row["data_type"]) &
            (stats_df["run_id"] == new_row["run_id"]) &
            (stats_df["mode"] == new_row["mode"])
        )
        stats_df = stats_df[~match]

        # Append new row
        stats_df = pd.concat([stats_df, pd.DataFrame([new_row])], ignore_index=True)

        # Save
        stats_df.to_csv(self.stats_path, index=False)



    def add_token_count(self, prompt, call_type: str) -> None:
        """
        Count token and update total_tokens dict.
        
        :param prompt: prompt string
        :param call_type: one of tfst_call, pfst_call, gfst_call, cross_type_call, semantic_meaning_call
        """
        token_count = count_tokens_in_request(get_model(), prompt)
        self.total_tokens[call_type] += token_count

    @abstractmethod
    def get_input_data(self, use_presaved):
        """
        Input DataFrame Creation

        :param use_presaved: use cached dataframe stored as CSV
        :return: dataframe where each row corresponds to a given table in the universe
        """
        pass

    def get_kv_store_actor(self):
        """
        To Cache GPT calls, we use the KV Store class, which is bound to a Ray Actor for parallelization.

        :return: kv store actor
        """
        if not os.path.exists(self.key_value_store_name):
            pickle.dump({}, open(self.key_value_store_name, 'wb'))

        return KeyValueStore.remote(self.key_value_store_name, clear_cache=False)
    
    def get_tfsts_from_llm(self, data_df, use_presaved: bool = False, batch_size: int = 300, sleep_time: int = 5):
        """
        Get T-FSTs generated by the LLM, either from cache or batched API call.

        :param data_df: input dataframe
        :param use_presaved: load from cache if True
        :param batch_size: number of tasks per batch
        :param sleep_time: delay between batches (seconds)
        :return: list of tfst code strings (one per row in data_df)
        """
        import time

        if use_presaved:
            return list(pd.read_csv(self.tfst_data_name)['tfsts'])

        # kv_actor = self.get_kv_store_actor()
        kv_actor = self.kv_actor
        results = []
        total = len(data_df)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = data_df.iloc[start:end]
            tasks = []

            for ix, row in batch.iterrows():
                status = f"{ix+1}/{total}"
                input_args = (
                    f"{row.data_product}/{row.file_name}",
                    row.str_col_summary
                )
                prompt = col_to_dataset_sem_type_prompt(*input_args)
                self.add_token_count(prompt, "tfst_call")
                tasks.append(
                    code_compiling_func.remote(
                        status,
                        input_args,
                        col_to_dataset_sem_type_prompt,
                        self.tfst_llm_params,
                        kv_store_actor=kv_actor,
                        return_non_compiling_code=True
                    )
                )

            batch_results = ray.get(tasks)
            results.extend(batch_results)

            if end < total:
                time.sleep(sleep_time)

        pd.DataFrame({'tfsts': results}).to_csv(self.tfst_data_name, index=False)
        return results

        


    def get_gfsts_from_llm(self, g, root_to_matches, use_presaved: bool = False, batch_size: int = 300, sleep_time: int = 5):
        """
        Get G-FSTs generated by the LLM, either from cache or using batched parallelized API calls.

        :param g: networkx graph (tree structure) from Col -> T-FSTs -> P-FSTs
        :param root_to_matches: Dict mapping G-FST name (str) to list of matched P-FST node names
        :param use_presaved: if True, load from CSV cache
        :param batch_size: number of LLM queries to send in parallel per batch
        :param sleep_time: seconds to sleep between batches (rate limiting)
        :return: list of (gfst_name, generated_code) pairs
        """
        import time

        if use_presaved:
            return [list(row) for row in pd.read_csv(self.gfst_data_name).values]

        # kv_actor = self.get_kv_store_actor()
        kv_actor = self.kv_actor
        results = []
        total = len(root_to_matches)
        all_items = list(root_to_matches.items())

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = all_items[start:end]
            tasks = []

            for ix, (gfst_name, p_fst_nodes) in enumerate(batch, start=start):
                status = f"{ix+1}/{total}"
                input_args = [[g.nodes[n]['str_class_def'] for n in p_fst_nodes]]
                prompt = sem_types_to_general_sem_type_prompt(*input_args)
                self.add_token_count(prompt, "gfst_call")
                tasks.append(
                    code_compiling_func.remote(
                        status,
                        input_args,
                        sem_types_to_general_sem_type_prompt,
                        self.gfst_llm_params,
                        return_non_compiling_code=True,
                        kv_store_actor=kv_actor
                    )
                )

            batch_results = ray.get(tasks)
            results.extend([[gfst_name, result] for (gfst_name, _), result in zip(batch, batch_results)])

            if end < total:
                time.sleep(sleep_time)

        pd.DataFrame(results).to_csv(self.gfst_data_name, index=False)
        return results

    def get_semantic_meaning_from_llm(self, data_df, use_presaved, batch_size=300, sleep_time: int = 5):
        """
        Gets semantic meaning generated by the LLM, either from cache or using parallelized API call.

        :param data_df: input dataframe
        :param use_presaved: use cached GPT result stored as CSV
        :return: list of strings where each string corresponds to the domain knowledge for a given table
        """
        if use_presaved:
            return list([item[0] for item in pd.read_csv(self.semantic_meaning_data_name).values])
        
        results = []
        # kv_actor = self.get_kv_store_actor()
        kv_actor = self.kv_actor
        for i in range(0, len(data_df), batch_size):
            batch_indices = data_df.index[i:i+batch_size]
            batch_tasks = [
                text_generation_func.remote(
                    f'{ix}/{len(data_df)}',
                    (
                        data_df.loc[ix].data_product + '/' + data_df.loc[ix].file_name,
                        data_df.loc[ix].str_col_summary
                    ),
                    col_to_semantic_meaning_prompt,
                    self.semantic_meaning_llm_params,
                    kv_store_actor=kv_actor,
                ) for ix in batch_indices
            ]
            for ix in batch_indices:
                prompt = col_to_semantic_meaning_prompt(
                    data_df.loc[ix].data_product + '/' + data_df.loc[ix].file_name,
                    data_df.loc[ix].str_col_summary
                )
                self.add_token_count(prompt, "semantic_meaning_call")
            results += ray.get(batch_tasks)
            time.sleep(sleep_time)
        
        pd.DataFrame({'semantic_meaning': results}).to_csv(self.semantic_meaning_data_name, index=False)
        return results

    
    def generate_product_level_pfst_from_llm(self,
                                    grouped_df: pd.DataFrame,
                                    use_presaved: bool = False,
                                    batch_size: int = 300,
                                    sleep_time: int = 5) -> list[str]:
        """
        For each batch-row in grouped_df, call LLM to generate the P-FST classes + mapping,
        processing in batches to avoid rate limits. Returns list of raw code strings from GPT.
        """
        if use_presaved:
            return list(pd.read_csv(self.pfst_data_name)['code'])

        # kv_actor = self.get_kv_store_actor()
        kv_actor = self.kv_actor
        results = []
        total = len(grouped_df)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = grouped_df.iloc[start:end]
            tasks = []
            for idx, row in batch.iterrows():
                status = f"{idx+1}/{total}"
                # pass the pieces directly to the prompt function
                input_args = (
                    row.data_product,
                    row.domain_knowledge_str,
                    row.combined_summary_meaning
                )
                prompt = product_generate_pfst_prompt(*input_args)
                self.add_token_count(prompt, "pfst_call")
                tasks.append(
                    code_compiling_func.remote(
                        status,
                        input_args,
                        product_generate_pfst_prompt,
                        self.pfst_llm_params,
                        kv_store_actor=kv_actor,
                        return_non_compiling_code=True
                    )
                )

            # dispatch this batch and collect
            batch_results = ray.get(tasks)
            results.extend(batch_results)

            # pause before next batch
            if end < total:
                time.sleep(sleep_time)

        # cache for future use
        pd.DataFrame({'code': results}).to_csv(self.pfst_data_name, index=False)
        return results

    def get_cross_type_casts_from_llm(self, g, gfst_to_matches, use_presaved: bool = False, batch_size: int = 300, sleep_time: int = 5):
        """
        Get cross_type_cast functions generated by the LLM, either from cache or batched API call.

        :param g: networkx graph (Col -> T-FST -> P-FST -> G-FST)
        :param gfst_to_matches: Dict[G-FST node name -> List[G-FST neighbors]]
        :param use_presaved: load from cache if True
        :param batch_size: number of tasks per batch
        :param sleep_time: delay between batches
        :return: list of [gfst_name, cross_type_cast_code_string]
        """
        import time

        if use_presaved:
            return [list(row) for row in pd.read_csv(self.crosstypecast_data_name).values]

        # kv_actor = self.get_kv_store_actor()
        kv_actor = self.kv_actor
        results = []
        all_items = list(gfst_to_matches.items())
        total = len(all_items)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = all_items[start:end]
            tasks = []

            for ix, (gfst, matching_gfsts) in enumerate(batch, start=start):
                status = f"{ix+1}/{total}"
                input_args = [
                    g.nodes[gfst]['str_class_def'],
                    [g.nodes[n]['str_class_def'] for n in matching_gfsts]
                ]
                prompt = cross_type_cast_prompt(*input_args)
                self.add_token_count(prompt, "cross_type_call")
                tasks.append(
                    code_compiling_func.remote(
                        status,
                        input_args,
                        cross_type_cast_prompt,
                        self.crosstypecast_llm_params,
                        return_non_compiling_code=True,
                        kv_store_actor=kv_actor
                    )
                )

            batch_results = ray.get(tasks)
            results.extend([[gfst, result] for (gfst, _), result in zip(batch, batch_results)])

            if end < total:
                time.sleep(sleep_time)

        pd.DataFrame(results).to_csv(self.crosstypecast_data_name, index=False)
        return results

    def build_graph(self, batch_size=1000, sleep_time=0, use_presaved=False):
        start_time = time.time()
        if self.use_faster:
            g = self.build_graph_with_faster(self.graph_name, batch_size, sleep_time, use_presaved)
        else:
            g = self.build_graph_with_fstogen(self.graph_name, batch_size, sleep_time, use_presaved)
        end_time = time.time()
        self.log_stats(end_time - start_time)
        return g

    def build_graph_with_fstogen(self, graph_name, batch_size=500, sleep_time=0,use_presaved=False):
        """
        FST and Graph Generation

        :param graph_name: name of generated graph to be pickle'd at the end.
        :param use_presaved: use cached CSV for generation instead of API calls.
        :return: generated ontology as a networkx graph
        """
        if use_presaved:
            for item in [self.tfst_data_name, self.gfst_data_name, self.crosstypecast_data_name]:
                assert os.path.exists(item), f'{item} doesnt exist!'

        print('Start getting input data...')
        data_df = self.get_input_data(use_presaved=use_presaved)

        print('Start getting tfsts from llm...')
        tfsts = self.get_tfsts_from_llm(data_df, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        self.api_calls["tfst_call"] += len(tfsts)
        data_df.loc[:, 'tfsts'] = tfsts

        non_compile_ixs = []
        for ix, row in data_df.iterrows():
            try:
                ast.parse(row.tfsts)
            except Exception as e:
                non_compile_ixs.append(ix)

        data_df = data_df.loc[~data_df.index.isin(non_compile_ixs)]
        extract_class_and_mapping_dicts_from_str(data_df, 'tfsts', keep_underscore=False)
        unrolled_df = run_per_col(data_df, self.table_dir)

        print('Start building leaves...')
        g = build_leaves(unrolled_df, self.table_dir)
        merge_common_names_across_products(g)
        root_nodes = get_root_nodes(g)

        filtered_root_nodes = []
        for root_node in root_nodes:
            _, _, _, c_name = root_node.split(':')

            if not (c_name.isascii() and c_name.islower() and ' ' not in c_name and '_ ' not in c_name):
                print(f"[Skip] Invalid class name in root: {root_node}")
                continue

            filtered_root_nodes.append(root_node)

        root_nodes = filtered_root_nodes

        root_to_matches = defaultdict(set)
        for root_node in root_nodes:
            _, _, _, name = root_node.split(':')
            root_to_matches[name].add(root_node)

        print('Start generating gfsts from llm...')
        gfsts = self.get_gfsts_from_llm(g, root_to_matches, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)

        build_general_types(g, gfsts, root_to_matches, force_gen_type_name=self.force_gen_types)
        self.api_calls["gfst_call"] += len(gfsts)
        gfst_to_matches = get_matches_per_gen_type(g)

        print('Start generating cross type casts from llm...')
        cross_type_casts = self.get_cross_type_casts_from_llm(g, gfst_to_matches, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        
        add_cross_type_casts(g, gfst_to_matches, [matches for (root, matches) in cross_type_casts], use_close_matches=self.use_close_matches_cross_type_cast, keep_underscore=False)
        self.api_calls["cross_type_call"] += len(cross_type_casts)
        clean_disconnected_nodes(g)
        pickle_graph(g, graph_name)
        return g


    def build_graph_with_faster(self, graph_name, batch_size=500, sleep_time=0, use_presaved=False):
        """
        FST and Graph Generation

        :param graph_name: name of generated graph to be pickle'd at the end.
        :param use_presaved: use cached CSV for generation instead of API calls.
        :return: generated ontology as a networkx graph
        """
        if use_presaved:
            for item in [self.pfst_data_name, self.gfst_data_name, self.crosstypecast_data_name, self.semantic_meaning_data_name]:
                assert os.path.exists(item), f'{item} doesnt exist!'

        # get statistical summary of the data
        print('Start getting input data...')
        data_df = self.get_input_data(use_presaved=use_presaved)

        # get potential semantic type and semantic meaning for each column
        table_semantic_meaning = self.get_semantic_meaning_from_llm(data_df, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        self.api_calls["semantic_meaning_call"] += len(table_semantic_meaning)
        data_df.loc[:, 'table_semantic_meaning'] = table_semantic_meaning
        print('Start parsing to col...')
        # parse the statistical summary and semantic meaning into one row per column
        data_df = parse_to_col(data_df)
        print('Start preparing prompt batches...')
        # for each product, get p-fst
        product_to_batches = prepare_prompt_batches(data_df, max_cols_per_prompt=25)

        input_data_for_pfst = get_input_data_for_grouped_semantic_types(data_df, product_to_batches)

        print('Start generating p-fst...')
        # generate p-fst
        pfst = self.generate_product_level_pfst_from_llm(input_data_for_pfst, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        self.api_calls["pfst_call"] += len(pfst)
        data_df = extract_class_defs_via_mapping(data_df, pfst)
        data_df.dropna(subset=['class_def'], inplace=True)

        # check and filter out invalid class_def
        non_compile_ixs = []
        for ix, row in data_df.iterrows():
            try:
                ast.parse(row.class_def)
            except Exception as e:
                non_compile_ixs.append(ix)

        data_df = data_df.loc[~data_df.index.isin(non_compile_ixs)]

        print('Start cleaning and standardizing class_def...')
        # clean and standardize class_def
        data_df.loc[:, 'class_def'], data_df.loc[:, 'class_name'] = clean_and_standardize_class_defs(data_df, keep_underscore=True)

        unrolled_df = materialize_flattened_per_col(data_df, self.table_dir, keep_underscore=True)
        
        unrolled_df.to_csv(f'{self.data_store_dir}/{self.data_type}_unrolled_df.csv', index=False)
        print('Start building leaves...')
        g = build_leaves(unrolled_df, self.table_dir)
        merge_common_names_across_products(g)
        root_nodes = get_root_nodes(g)

        filtered_root_nodes = []
        for root_node in root_nodes:
            _, _, _, c_name = root_node.split(':')

            if not (c_name.isascii() and c_name.islower() and ' ' not in c_name and '_ ' not in c_name):
                print(f"[Skip] Invalid class name in root: {root_node}")
                continue

            filtered_root_nodes.append(root_node)

        root_nodes = filtered_root_nodes

        root_to_matches = defaultdict(set)
        for root_node in root_nodes:
            _, _, _, name = root_node.split(':')
            root_to_matches[name].add(root_node)

        print('Start generating gfsts from llm...')
        gfsts = self.get_gfsts_from_llm(g, root_to_matches, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        self.api_calls["gfst_call"] += len(gfsts)
        # build general types
        build_general_types(g, gfsts, root_to_matches, force_gen_type_name=self.force_gen_types)
        
        print('Start generating cross type casts from llm...')
        gfst_to_matches = get_matches_per_gen_type(g)
        cross_type_casts = self.get_cross_type_casts_from_llm(g, gfst_to_matches, batch_size=batch_size, sleep_time=sleep_time, use_presaved=use_presaved)
        self.api_calls["cross_type_call"] += len(cross_type_casts)
        # add cross type casts
        add_cross_type_casts(g, gfst_to_matches, [matches for (root, matches) in cross_type_casts], use_close_matches=self.use_close_matches_cross_type_cast, keep_underscore=True)
        clean_disconnected_nodes(g)
        pickle_graph(g, graph_name)

        return g