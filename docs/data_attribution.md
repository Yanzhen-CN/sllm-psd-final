# Third-party data attribution

The frozen development cohort contains a small subset of public GSM8K and MBPP prompts. No full dataset, model weights, private conversations, personal account information, or cluster credentials are provided. The prompts and hashes are retained to preserve the experiment identity; some math questions have the project's appended answer-format instruction. The remaining serving cohort is represented by source IDs and hashes, reconstructed locally using pinned dataset revisions.

- GSM8K: Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021), [dataset](https://github.com/openai/grade-school-math), MIT license. Copyright (c) 2021 OpenAI. License text below.
- MBPP: Austin et al., *Program Synthesis with Large Language Models* (2021), [Google Research dataset](https://github.com/google-research/google-research/tree/master/mbpp), CC BY 4.0. Original authors credited; [license](https://creativecommons.org/licenses/by/4.0/). Selected training/validation prompts are used for research profiling, not claimed as newly authored data.
- Exact revisions: [dataset lock](../datasets.lock.json), [full MBPP identity](../experiments/mbpp-full-source-identity.json). Upstream code and checkpoints retain their respective licenses; see [upstream lock](../repos.lock.yaml).

## GSM8K MIT license

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
