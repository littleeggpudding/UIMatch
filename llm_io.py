from openai import OpenAI
from pydantic import BaseModel
import time
from qwen_vl_utils import process_vision_info

def deepseek_chat(system_prompt, user_prompt, args, temperature, samples):
    # client = OpenAI(api_key=args.openai_api_key, base_url="https://api.deepseek.com")

    if 'deepseek' in args.base_model:
        client = OpenAI(api_key=args.deepseek_key, base_url="https://api.deepseek.com")

    if 'o4-mini' in args.base_model:
        temperature = 1

    # find documents
    if "location relationships by combining GUI and XML information" in system_prompt:
        # completions = client.beta.chat.completions.parse(
        #     model=args.base_model,
        #     temperature=temperature,
        #     # n=samples,  # Request multiple completions
        #     messages=[
        #         {
        #             "role": "system", 
        #             "content": system_prompt
        #         },
        #         {
        #             "role": "user",
        #             "content": user_prompt['ori_analyze']
        #         },
        #         {
        #             "role": "user",
        #             "content": user_prompt['update_analyze']
        #         }
        #     ]
        # )
        # # print(completions)

        # results = ''
        # for key, completion in enumerate(completions.choices):
        #     key += 1
        #     result = completion.message.content
        #     results += result
        #     # print(result)

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                        {
                            "role": "system", 
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_prompt['ori_analyze']
                        },
                        {
                            "role": "user",
                            "content": user_prompt['update_analyze']
                        }
            ],
            stream=False
        )

        # response = client.chat.completions.create(
        #     model="deepseek-chat",
        #     messages=[
        #         {"role": "system", "content": "You are a helpful assistant."},
        #         {"role": "user", "content": "Hello, how are you?"}
        #     ],
        #     stream=False
        # )

        results = ''
        results += response.choices[0].message.content

        print(response.choices[0].message.content)

    # print(type(results))
    # Extract token usage information
    token_usage = {}
    # usage = completions.usage
    # token_usage['base_model'] = args.base_model
    # token_usage['prompt_tokens'] = usage.prompt_tokens
    # token_usage['completion_tokens'] = usage.completion_tokens
    # token_usage['total_tokens'] = usage.total_tokens

    print(type(token_usage))
    print(token_usage)



    return results, token_usage  # Return a dict of results

def qwen_chat(system_prompt, user_prompt, args, model, processor):

    # find documents
    if system_prompt:
        # Preparation for inference
        messages=[
                {
                    "role": "system", 
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt['ori_analyze'] 
                },
                {
                    "role": "user",
                    "content": user_prompt['update_analyze']
                }
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        # Inference: Generation of the output
        generated_ids = model.generate(**inputs, max_new_tokens=4096, temperature=0.6)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        # print(output_text)

        results = output_text[0]

    token_usage = {}

    # print(type(token_usage))
    # print(token_usage)

    # if 'Request too large' in str(completion):
    # time.sleep(10)

    return results, token_usage  # Return a dict of results

def aliyun_chat(system_prompt, user_prompt, args, temperature, samples):
    client = OpenAI(
        # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
        api_key=args.qwen_api_key,
        # base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    )
    completions = client.chat.completions.create(
        model=args.base_model,  # 此处以qwen-vl-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        # temperature=temperature,
        messages=[
                {
                    "role": "system", 
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt['ori_analyze']
                },
                {
                    "role": "user",
                    "content": user_prompt['update_analyze']
                }
            ]
        )
    # print(completions.model_dump_json())

    completions_dict = completions.model_dump_json()

    results = ''
    # results = completions_dict["choices"][0]


    for key, completion in enumerate(completions.choices):
        key += 1
        result = completion.message.content
        results += result
        print(result)

    # print(type(results))
    # Extract token usage information
    token_usage = {}
    usage = completions.usage
    token_usage['base_model'] = args.base_model
    token_usage['prompt_tokens'] = usage.prompt_tokens
    token_usage['completion_tokens'] = usage.completion_tokens
    token_usage['total_tokens'] = usage.total_tokens

    # print(type(token_usage))
    # print(token_usage)

    # time.sleep(20)
    return results, token_usage  # Return a dict of results

def openai_chat(system_prompt, user_prompt, args, temperature, samples):


    client = OpenAI(api_key=args.openai_api_key)

    if 'deepseek' in args.base_model:
        client = OpenAI(api_key=args.deepseek_key, base_url="https://api.deepseek.com")

    if 'o4-mini' in args.base_model:
        temperature = 1

    # find documents
    if system_prompt:
        completions = client.beta.chat.completions.parse(
            model=args.base_model,
            temperature=temperature,
            # n=samples,  # Request multiple completions
            messages=[
                {
                    "role": "system", 
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt['ori_analyze']
                },
                {
                    "role": "user",
                    "content": user_prompt['update_analyze']
                }
            ]
        )
        # print(completions)

        results = ''
        for key, completion in enumerate(completions.choices):
            key += 1
            result = completion.message.content
            results += result
            # print(result)

    # print(type(results))
    # Extract token usage information
    token_usage = {}
    usage = completions.usage
    token_usage['base_model'] = args.base_model
    token_usage['prompt_tokens'] = usage.prompt_tokens
    token_usage['completion_tokens'] = usage.completion_tokens
    token_usage['total_tokens'] = usage.total_tokens

    print(type(token_usage))
    print(token_usage)

    # if 'Request too large' in str(completion):
    # time.sleep(10)



    return results, token_usage  # Return a dict of results