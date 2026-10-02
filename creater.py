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
from pipeline_graph import CreateGraph
from ray_cmds import Params
import pandas as pd
import os
from util import df_reader, df_reader_v2, get_col_summary


class DataCreator(CreateGraph):
    def __init__(self, data_type, use_faster, run_id=None):
        super().__init__(data_type, use_faster, run_id)
        self.tfst_llm_params = Params(MAX_TOKENS=5000, USE_CACHE=True, USE_LARGE=False)

        self.semantic_meaning_llm_params = Params(MAX_TOKENS=5000, USE_CACHE=True, USE_LARGE=False)
        self.grouped_semantic_types_llm_params = Params(MAX_TOKENS=10000, USE_CACHE=True, USE_LARGE=False)

        self.gfst_llm_params = Params(MAX_TOKENS=4096, USE_CACHE=True)

        self.crosstypecast_llm_params = Params(MAX_TOKENS=4096, USE_CACHE=True)

    def get_input_data(self, use_presaved):
        if use_presaved:
            data_df = pd.read_csv(self.dataset_df_name)
            return data_df
        else:
            csv_dirs = list(filter(lambda x: os.path.isdir(os.path.join(self.table_dir, x)), os.listdir(self.table_dir)))

            info = {}
            for csv_dir in csv_dirs:
                d_files = []
                csv_files = []
                top_csv_dir = os.path.join(self.table_dir, csv_dir)
                for f_name in os.listdir(top_csv_dir):
                    if 'dictionary' in f_name.lower():
                        d_files.append(f_name)
                    else:
                        if f_name.endswith('.csv') and os.access(os.path.join(os.path.join(top_csv_dir, f_name)),
                                                                 os.R_OK):
                            csv_files.append(f_name)
                info[csv_dir] = {'data_dictionary': d_files, 'csvs': csv_files}

            df = pd.DataFrame.from_dict(info, orient='index')

            col_summaries = []
            errors = []
            for dp, row in df.iterrows():
                for f_name in row.csvs:
                    t = df_reader(os.path.join(self.table_dir, dp, f_name), max_rows=1e5)
                    col_summaries.append([dp, f_name, get_col_summary(t)])

            data_df = pd.DataFrame(col_summaries,
                                   columns=['data_product', 'file_name', 'str_col_summary'], dtype=object).dropna(subset=['str_col_summary'])
            data_df.to_csv(self.dataset_df_name, index=False)
            return data_df

class HarvardGraphCreator(CreateGraph):
    def __init__(self, data_type, use_faster, run_id=None):
        super().__init__(data_type, use_faster, run_id)

    def get_input_data(self, use_presaved):
        if use_presaved:
            data_df = pd.read_csv(self.dataset_df_name)
            return data_df
        else:
            csv_dirs = list(filter(lambda x: os.path.isdir(os.path.join(self.table_dir, x)),
                                   os.listdir(self.table_dir)))

            info = {}
            for csv_dir in csv_dirs:
                d_files = []
                csv_files = []
                top_csv_dir = os.path.join(self.table_dir, csv_dir)
                for f_name in os.listdir(top_csv_dir):
                    if 'dictionary' in f_name.lower():
                        d_files.append(f_name)
                    else:
                        if f_name.endswith('.csv') and os.access(os.path.join(os.path.join(top_csv_dir, f_name)),
                                                                 os.R_OK):
                            csv_files.append(f_name)
                info[csv_dir] = {'data_dictionary': d_files, 'csvs': csv_files}

            df = pd.DataFrame.from_dict(info, orient='index')

            col_summaries = []
            for dp, row in df.iterrows():
                for f_name in row.csvs:
                    t = df_reader_v2(os.path.join(self.table_dir, dp, f_name), max_rows=1e5)
                    with open(os.path.join(self.table_dir, dp, f_name.replace('.csv', '.txt')), 'r') as r:
                        first_line = r.readline()
                        d_name, d_descrip = first_line.split('|^|')
                    col_count = 0
                    for col in t.columns:
                        if t[col].isna().all():
                            col_count += 1

                    col_summaries.append(
                        [dp, f_name, get_col_summary(t)])

            data_df = pd.DataFrame(col_summaries, columns=['data_product', 'file_name', 'str_col_summary'],
                                   dtype=object).dropna(subset=['str_col_summary'])
            data_df.to_csv(self.dataset_df_name, index=False)
            return data_df