---
title: "Tiny Eval: Build an LLM Evaluation Framework from Scratch"
description: "Build a two-stage LLM evaluation framework: model inference with a fitting prompt and truncation, then scoring with F1, ROUGE, and accuracy metrics."
---

Live coding session on building an LLM evaluation system from scratch: [Live link](https://meeting.tencent.com/v2/cloud-record/share?id=8b9cf6ca-add6-477b-affe-5b62e2d8f27e&from=3)

Below I will guide you step by step through a simple LLM evaluation framework. This framework uses a two-stage evaluation system, which we call `TinyEval`. It covers the core features of general `LLM` evaluation and supports generative, discriminative, and selection evaluation problems. The framework mainly has an `inference` part and an `eval` part. The goal is to help you better understand the principles and implementation of LLM evaluation.

## 1. What is the project's motivation?
If you are new to `LLM`, have you had similar confusion:

1. Are the evaluation metrics of each model all over the place? A beginner cannot understand them, and it is hard to learn?
2. Do you not know how to choose an evaluation `metric`, and cannot think of any `metric` besides `rouge` and `blue`?
3. Do you want the `LLM` to do multiple-choice questions, but the model outputs a whole lot of text? How do you evaluate its selection ability?
4. Models are all over the place, and domain tasks are all over the place too. Besides `human_eval`, how do you provide convincing quantitative performance metrics for personalized tasks?

So, this project will unlock each of the confusions above for you, one by one!

## 2. What processes does Eval include?
First, you must clarify the basic `pipeline` of an evaluation task. The figure below shows a brief flow of an evaluation task:

<div align=center>
    <img src="/images/tinyeval/Eval/docs/compass.webp" alt="Evaluation pipeline flow: task, metric, prompt, extraction, and score" style="width:70%;" width="1170" height="906">
</div>


- First, set a reasonable evaluation `metric` according to the task type of the target dataset.
- Summarize the model guidance `prompt` according to the form of the target data.
- Adopt a reasonable extraction method according to the model's initial prediction result.
- Compute the score for the corresponding `pred` and `anwser`.

OK, the points above are all the module contents of the TinyEval repository.

## 3. Supported Evaluation Datasets and Evaluation Metrics.
The adopted datasets are [here](./Eval/dataset/). The datasets and types currently available are as follows (more will be added over time!):

|name|type|metric|
|---|---|---|
|multi_news|Long-text QA|Rouge|
|multifieldqa_zh|Short-text QA|F1|
|trec|Generative selection|accuracy|

You can explore the task you need. Next, I will also explain the evaluation steps to you step by step.

## Introduction to the Evaluation Process.
After seeing the metrics above, do you have questions like these:
- What? `F1` is not a classification metric. How did it get into `llm` evaluation?
- Does `accuracy` not need `label` tags? How did it get into generative tasks?

Okey, this section mainly explains the questions above. If you have a solid foundation, you can explore the [related code](./Eval/metrics.py) on your own first.

### 1. Generative F1

#### 1.1 Model Inference
- First, for an evaluation dataset, we must construct a guidance prompt. This prompt guides the llm to generate the answer we want. For existing datasets, most of them provide a corresponding prompt. When you evaluate your own dataset, you can also design your own. Take `multifieldqa_zh` as an example. Its guidance prompt is:
```
Read the following text and answer briefly in Chinese:\n\n{context}\n\nNow answer the question below based on the article above. Give only the answer, do not output any other words.\n\nQuestion: {input}\nAnswer:
```
- After that, specify the input length of the model. Here this mainly defines how many tokens are sent into the model each time. In general, to pursue performance, you can set it to the model's maximum length. You can look it up in `config.json` in the downloaded model file, under "max_position_embeddings". You can also not set it, and use the default maximum length. But this project sets it to 2048, mainly for demonstration purposes~

- After that, create the whole model. Here I created a class for the whole model. You can refer to it to assemble any other model:
```python
class BaseLLM:
    def __init__(self, path: str, model_name: str) -> None:
        self.path = path
        self.model_name = model_name

    def build_chat(self, tokenizer: str, prompt: str, model_name: str):
        pass

    def load_model_and_tokenizer(self, path: str, model_name: str, device):
        pass

    def post_process(self, response: str, model_name: str):
        pass

    def get_pred(self, data: list, max_length: int, max_gen: int, prompt_format: str, device, out_path: str):
        pass
```
- Parameter explanation: `build_chat` uses the model's own data loading form. Take `internlm2` as an example. It is
```python
def build_chat(self, prompt):
        prompt = f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n'
        return prompt
```
- The model and tokenizer need no explanation. The post-processing part depends on the model's form, so you can decide whether you need it. The key point is the `get_pred` function:

```python
def get_pred(self, data, max_length, max_gen, prompt_format, device, out_path):
        model, tokenizer = self.load_model_and_tokenizer(self.path, device)
        for json_obj in tqdm(data):
            prompt = prompt_format.format(**json_obj)
            # Truncate in the middle, because both ends hold key information.
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
            if len(tokenized_prompt) > max_length:
                half = int(max_length/2)
                prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)

            prompt = self.build_chat(prompt)

            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            # Represents the length of the tokens fed in
            context_length = input.input_ids.shape[-1]
            eos_token_id = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(["<|im_end|>"])[0]]

            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                do_sample=False,
                temperature=1.0,
                eos_token_id=eos_token_id,
            )[0]
            
            pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
            pred = self.post_process(pred)
            
            with open(out_path, "a", encoding="utf-8") as f:
                json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, f, ensure_ascii=False)
                f.write('\n')
``` 

- Some of you may ask: why go through all this trouble? Is it not easier to just use `model.chat()`?
- Okey! This function gives you the answer. The reason is the truncation strategy. For a model, especially when you have set the input length, if you use the stage command, the model truncates at the end of the input. But because the guidance `prompt` exists, both ends of the `inputs` hold key information. So you must keep the information at both ends and truncate the middle part. Only then can you preserve the output quality to the maximum extent!

> tips: For the `get_pred` part, you can refer to the `chat` function in each model's own `model` script (`internlm2` has it in `modeling_internlm2.py`). This also helps you better understand the raw text input and the structured model output.

#### 1.2 Result Evaluation
Show the example directly:
```
"pred": "57081.86 yuan (元)", "answers": "57081.86 yuan (人民币57081.86元。)"
```
- First, through data cleaning and `jieba` tokenization, the short sentence is split into word groups. Take the example text as an example. After tokenization and removal of punctuation and other operations, we get the following output:
```
"pred": ['5708186', 'yuan'], "answers": ['renminbi', '5708186', 'yuan']"
```
Here, the original example uses `jieba` for Chinese segmentation. In this English gloss, the Chinese tokens are translated to English words to illustrate the tokenization result.

Then we send the two "clean" outputs above into the `f1` scoring function as follows:
```python
def f1_score(prediction, ground_truth, **kwargs):
    # Counter stores each sentence's words and their counts as a dict. The & operator returns the key-value pairs of the elements common to both Counters
    common = Counter(prediction) & Counter(ground_truth)
    # Show the count of elements common to prediction and gt
    num_same = sum(common.values())                       
    if num_same == 0:
        return 0
    # That is, the ratio of the number of correctly predicted samples to the total number of predicted samples
    precision = 1.0 * num_same / len(prediction)
    # The ratio of the number of correctly predicted samples to the total number of actual samples         
    recall = 1.0 * num_same / len(ground_truth)           
    f1 = (2 * precision * recall) / (precision + recall)
    return f1
```
- First, record the elements shared by the two lists. Then count the total number of shared elements. Finally, compute the scores separately according to the definitions of precision and recall.
- Then you get the corresponding score for that result. Finally, take the average of all results to get the `F1_score` of that `task`.

### 2. Reflection
Of course, these are only the basic `metric` evaluation indicators. Perhaps an attentive reader has already noticed the corresponding loopholes. For example, in the predictions above, the compared results both went through the corresponding rule extraction. If, for example, the `answer` is "Xiamen University" and the `pred` is "not Xiamen University" or "Xia Da", then the results of the two are biased under the current scoring metric.

Of course, a more accurate evaluation metric is also a goal that academia keeps working toward. This project will also keep up with more advanced evaluation strategies in time. Experts are also welcome to send PRs!!

## 😆Successfully Running!

### 1. get inference results
```python
python inference.py
```

### 2. get eval results
```python
python eval.py
```

## support metrics
1. F1 score
2. rouge-series/blue-series
3. accuracy

## Support for Custom Evaluation
Our repo also supports custom evaluation. If you have custom sft data, we name it `custom_zh`, or `custom_en` if it is in English. The data form is the same as the sft format, as follows:
```python
{
    "instruction": "Assume you are Zhen Huan, a woman by the emperor's side",
    "input": "Who are you?",
    "output": "I am Zhen Huan; my father is the Deputy Chief of the Court of Judicature."
}
```
Then you can evaluate a custom dataset~

## Reference & Acknowledgment
[LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508)
