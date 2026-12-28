# How to create ChatGPT from scratch

**by kvk Satish**

ChatGPT guesses the next word, again and again. In this course you build a small machine that does the same thing. You build it from zero, you train it, and you look inside it.

The course is a set of Jupyter notebooks, one for each chapter. Each chapter has stages. Each stage shows the code first, then a picture, then the result. Each line of code has a comment.

The course uses simple names: a *piece* (industry name: token), an *eye* (attention head), a *floor* (transformer block). Each stage has a table with our name and the industry name.

## The chapters

| Chapter | What you do |
|---|---|
| 1 · Prepare the text data | Cut a book into pieces and make exercises from it |
| 2 · Code the attention | Build the eyes that look at the other words |
| 3 · Build the GPT model | Put the floors together and let the machine write |
| 4 · Train the model | Measure the mistake, correct the numbers, watch it learn |
| 5 · Use a trained model | Load the numbers of GPT-2, talk to the big machine, and teach it your stories |
| 6 · Train on your own text | Train on your text in a dashboard that explains each number |

## What you get at the end

The full pipeline of a language model, on your own computer: a training from zero, numbers that a large lab trained, and an extra training of those numbers on your text.

We measure each machine on stories that it did not learn from. The number says: the machine is as unsure as a pick from N pieces. Lower is better.

| Machine | As unsure as a pick from |
|---|---|
| Random numbers, before the training | 51,666 pieces |
| Your small machine, after 1 minute of training from zero (Chapter 4) | 44 pieces |
| GPT-2 with the numbers of OpenAI (Chapter 5) | 21 pieces |
| GPT-2 after 3 more minutes of training on our stories (Chapter 5) | 10 pieces |

These numbers are from one run on our computer. Your numbers can be a little different.

## What you need

1. Python 3.12.
2. The packages: `pip install -r requirements.txt`

The text that the machine learns from is in this repository: `data/book.txt`. It is a book of short, simple stories from the open dataset TinyStories on Hugging Face. To use your own text, replace this file with a plain text file of 300,000 letters or more.

## How to start

On a Mac, double-click the file `Start the course.command`. On other computers:

1. Go to the folder `notebooks`.
2. Run `jupyter lab`.
3. Open Chapter 1.
4. Run one cell at a time with Shift + Enter, from the top to the bottom. Do not skip a cell.

The full course needs about 1 hour. The small machine has 7 million numbers. It trains on the processor in about 1 minute.

## The dashboard

Chapter 6 opens a dashboard in a new browser tab. There you train a new machine on the book or on your own text, without code. The dashboard measures the speed of your computer and it suggests the number of corrections. Each number on the page tells you what it means.

You can also start it directly: `python notebooks/dashboard.py`

We tested the course on a Mac with an Apple M4 Pro processor and Python 3.12.

## One more file for Chapter 5

Chapter 5 loads the numbers of GPT-2 (124M) that OpenAI trained. This file is large (548 MB), so it is not in this repository.

1. Download it: https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
2. Put it here: `data/gpt2/model.safetensors`

## Where the parts come from

We learned from these people and papers. Thank you.

| Part of the course | Source |
|---|---|
| The order of the chapters | Sebastian Raschka, *Build a Large Language Model (From Scratch)* |
| The stories that the machine learns from | Eldan and Li, *TinyStories*, 2023 (Hugging Face dataset `roneneldan/TinyStories`), license CDLA-Sharing-1.0 |
| Eyes that look at other words, and floors | Vaswani and others, *Attention Is All You Need*, 2017 |
| The machine of 2019 and its learned numbers | Radford and others (OpenAI), *GPT-2*, 2019 |
| The text cutter | Sennrich and others, *byte pair encoding*, 2016; the `tiktoken` library of OpenAI |
| Turn by place | Su and others, *RoFormer (RoPE)*, 2021 |
| Keep normal size | Zhang and Sennrich, *RMSNorm*, 2019 |
| Think with a gate | Shazeer, *GLU Variants Improve Transformer (SwiGLU)*, 2020 |
| The meaning table used two times | Press and Wolf, *weight tying*, 2017 |
| The helper for the corrections | Loshchilov and Hutter, *AdamW*, 2019 |
| The plan for the step size | Loshchilov and Hutter, *cosine schedule (SGDR)*, 2017 |

## License

The code and the course text: MIT license, see the file `LICENSE`. The stories in `data/book.txt`: CDLA-Sharing-1.0, see `data/book-credits.txt`.
