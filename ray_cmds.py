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
import ray
from prompt_utils import get_model, get_long_model, executor, format_code_output, fix_code

from semantic_type_base_classes import gen_base_class_file
gen_base_class_file()
from semantic_type_base_classes_gen import *

from dataclasses import dataclass
import dataclasses
import pickle
import openai

def test_exec(string):
    """
    Tests whether string compiles

    :param string: code string
    :return: if it compiles (bool)
    """
    try:
        exec(string)
        return True
    except Exception as e:
        return str(e)


@dataclass
class Params:
    MAX_RETRIES: int = 2
    MAX_TOKENS: int = 2048
    BATCH_SIZE: int = 1
    USE_LARGE: bool = False
    USE_CACHE: bool = True


def freeze_data_class(dc):
    """
    Freeze DataClass as tuple for KV Storage

    :param dc: of type Params
    :return: tuple of GPT Parameters
    """
    return dataclasses.astuple(dc)
    
def _code_compiling_func(status, str_prompt, gpt_params, return_non_compiling_code=False):
    """
    Executes a GPT call with retry logic and optional code fixing.
    """
    print(f'Working on {status}')
    lm_provider = get_long_model() if gpt_params.USE_LARGE else get_model()

    for attempt in range(gpt_params.MAX_RETRIES):
        try:
            output_list, _ = executor(
                lm_provider,
                str_prompt,
                {"provider_args": {"max_tokens": gpt_params.MAX_TOKENS, "n": gpt_params.BATCH_SIZE}}
            )

            error_outputs = []
            for output in output_list:
                if not output.strip():
                    raise ValueError("Empty output")

                prep_str = format_code_output(output)
                exec_output = test_exec(prep_str)

                if not isinstance(exec_output, str):
                    return prep_str
                else:
                    print(f'[Compile Error] on {status}: {exec_output}')
                    error_outputs.append([prep_str, exec_output])

            print(f'[Attempt {attempt+1}] Nothing compiled on {status}, trying fix_code...')
            fixed = fix_code(error_outputs[0], gpt_params)
            if not isinstance(test_exec(fixed), str):
                return fixed
            else:
                if return_non_compiling_code:
                    return error_outputs[0][0] if error_outputs else None
                return None

        except Exception as e:
            msg = str(e)
            print(f'[Error] Attempt {attempt+1} on {status}: {msg}')
            if 'context_length_exceeded' in msg or 'maximum context length' in msg:
                print(f'[Abort] Context length exceeded on {status}')
                break
            if 'rate limit' in msg.lower() or "429" in msg or "empty output" in msg:
                wait = 2 ** attempt
                print(f'[Retry] on {status}, sleeping {wait}s')
                time.sleep(wait)

    print(f'[FAIL] on {status}')
    return None

@ray.remote(max_calls=1)
def code_compiling_func(status, input_args, prompt_func, gpt_params,
                        kv_store_actor=None, return_non_compiling_code=False):
    """
    Wrapper around _code_compiling_func with Ray + caching support.
    """
    str_prompt = prompt_func(*input_args)
    cache_key = (str_prompt, freeze_data_class(gpt_params))

    if gpt_params.USE_CACHE and kv_store_actor is not None:
        cached = ray.get(kv_store_actor.get_value.remote(cache_key))
        if cached:
            print(f'[Cache Hit] on {status}')
            return cached

    result = _code_compiling_func(status, str_prompt, gpt_params, return_non_compiling_code)

    if kv_store_actor is not None:
        ray.get(kv_store_actor.set_value.remote(cache_key, result))

    return result

@ray.remote(max_retries=0)
def text_generation_func(status, input_args, prompt_func, gpt_params, kv_store_actor=None):
    print(f'Working on {status}')

    str_prompt = prompt_func(*input_args)
    cache_key = (str_prompt, freeze_data_class(gpt_params))

    if gpt_params.USE_CACHE and kv_store_actor is not None:
        cached = ray.get(kv_store_actor.get_value.remote(cache_key))
        if cached:
            print(f'On {status}: using cached result!')
            return cached

    lm_provider = get_long_model() if gpt_params.USE_LARGE else get_model()

    for attempt in range(5):
        try:
            output_list, _ = executor(
                lm_provider,
                str_prompt,
                {"provider_args": {"max_tokens": gpt_params.MAX_TOKENS, "n": gpt_params.BATCH_SIZE}}
            )

            if not output_list or not output_list[0].strip():
                raise ValueError("Empty output")

            result = output_list[0]

            if kv_store_actor is not None:
                ray.get(kv_store_actor.set_value.remote(cache_key, result))
            return result

        except Exception as e:
            msg = str(e)
            if isinstance(e, openai.error.RateLimitError) or "rate limit" in msg.lower() or "429" in msg or "empty output" in msg:
                wait = 2 ** attempt
                print(f"[Retry {attempt+1}] on {status}. Sleeping {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"[Error] on {status}: {e}")
                break

    print(f"[FAIL] on {status}")
    return "FAIL"




@ray.remote
class KeyValueStore:
    def __init__(self, kv_store_pickle_path, clear_cache=False):
        self.path = kv_store_pickle_path
        if not clear_cache:
            try:
                with open(self.path, 'rb') as f:
                    self.store = pickle.load(f)
            except EOFError:
                print("KV cache file is empty, starting fresh.")
                self.store = {}
        else:
            print('Clearing Cache!')
            self.store = {}

    def get_value(self, key):
        """
        Retrieve from KV Store Cache

        :param key: Key is a tuple of type (prompt, freeze_data_class(Params))
        :return: String Prompt
        """
        if key in self.store:
            return self.store[key]
        else:
            return None

    def set_value(self, key, value):
        """
        Sets KV Store Cache

        :param key: Key is a tuple of type (prompt, freeze_data_class(Params))
        :param value: String Prompt
        :return:
        """
        self.store[key] = value
        with open(self.path, 'wb') as f:
            pickle.dump(self.store, f)
