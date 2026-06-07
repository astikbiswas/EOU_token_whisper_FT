# ASSESMENT ON ADDING EOU TOKEN

## Model used and justification
In this work, we adopt Whisper as the primary ASR model, despite the assignment emphasizing streaming architectures such as RNN-T or Conformer.

Whisper (variant: base.en) provides strong transcription quality, robustness across acoustic conditions, and well-formed textual outputs (including punctuation), which are particularly beneficial for downstream tasks such as End-of-Utterance (EOU) detection. While Whisper is not inherently a streaming model, it can be adapted to near real-time operation using chunk-based processing with sliding windows and overlapping context. This enables low-latency inference, albeit without true incremental decoding.

The choice reflects a practical trade-off between implementation complexity and performance. Streaming ASR systems (e.g., RNN-T) require more sophisticated modeling and training pipelines, including alignment learning and joint network optimization. Given that my prior experience is primarily centered on HMM-DNN and transformer-based ASR models (e.g., Whisper and Conformer), and considering the assesment timeline, implementing a full streaming system posed me a higher development risk.

Nevertheless, with sufficient time, we are confident to impletment a streaming architecture like RNN-T would be feasible which is more aligned with real-time streaming use-case.

Overall, Whisper offers a reliable and efficient baseline, enabling us to focus on the core objective of this work—robust EOU detection—while maintaining strong transcription performance.

## Data used
Librispeech-PC: [Link](https://www.openslr.org/145/).
* 100 hour training set
* Clean dev and test set  

## Data Preparation (End-of-Utterance (EOU) Label Generation)
To incorporate End-of-Utterance (EOU) information into the training labels, We augment the original transcripts using forced alignment and rule-based segmentation. 

### 1. Word-Level Alignment using MFA

We first obtain time-aligned word boundaries using Montreal Forced Aligner (MFA).
From each TextGrid file, we are able to extract:

```
Word tokens
Start and end timestamps
```
### 2. Punctuation Recovery

Since MFA outputs do not contain punctuation, We align the forced-aligned words with the original transcript to recover punctuation marks (e.g., ., ?, !) while preserving the original casing.

Silence durations are then computed as the time gap between consecutive words.
```
silence = next_word.start − current_word.end
```
### 3. Rule-Based EOU Insertion

Inserted the <EOU> token into the transcript based on a combination of linguistic cues (punctuation) and acoustic cues (silence duration) as defined in the problem statement, but **We need to adapt rules as per Librispeech-PC.**

The following rules are applied:

#### Rule 1: Punctuation + Short Pause
```
If punctuation ∈ {., ?, !} AND silence ≥ 0.5s
→ insert <EOU>
```
This captures natural sentence endings with a brief pause.

#### Rule 2: Long Silence (No Punctuation Required)
```
If silence ≥ 0.5s
→ insert <EOU>
```
This handles cases where speakers pause significantly without explicit punctuation.

#### Rule 3: Fillers Require Longer Pause
Though this rule is not applied to Librispeech-PC
```
If word ∈ {uh, um, one, sec, second, ...} AND silence ≥ 1.2s
→ insert <EOU>
```
Fillers often occur mid-utterance; therefore, a longer silence is required to mark a true utterance boundary.

#### 5. Final Label Construction

The final modified transcript is constructed by:

Appending each word with its punctuation Inserting \<EOU\> tokens based on the above rules
Joining all tokens into a single sequence and adding an extra field in json as  *text_modified*

Example:
```
Original:
"He took the dose forthwith, and in a moment he was glowing."

Modified:
"He took the dose forthwith, <EOU> and in a moment he was glowing. <EOU>"
```
In this work, We did not use VAD, but VAD can complement the MFA to restore <EOU> in the transcripts of any given dataset. 

* Confirm silence duration
* Detect pauses missed by alignment

## Model Finetuning
We used two approaches for integrating End-of-Utterance (\<EOU\>) signals into the fine-tuning of Whisper.

### Approach 1: Treat \<EOU\> as Text (Post-Processing Token)

In this approach, \<EOU\> is inserted into the transcript during preprocessing described in last step (using silence and punctuation rules), **but is treated as a regular text sequence rather than a dedicated token**.

\<EOU\> appears in the label text as a string
No modification is made to the tokenizer or model vocabulary
The model implicitly learns to generate the pattern through standard sequence prediction

```
for input_id in processor.tokenizer('<EOU>')['input_ids']:
    print(input_id, processor.tokenizer.decode(input_id))
```
```
50257 <|startoftranscript|>
50258 <|en|>
50358 <|transcribe|>
50362 <|notimestamps|>
27 <
36 E
2606 OU
29 >
50256 <|endoftext|>
```
#### Advantages:

* No architectural changes required.
* Simple to implement.
* Compatible with pretrained tokenizer.

#### Limitations:

* \<EOU\> may be split into subword tokens (e.g., /<, EO, U, />).
* Harder for the model to learn consistent boundary representation.

### Approach 2: Add \<EOU\> as a Dedicated Token

In this approach, \<EOU\> is explicitly added as a new token in the tokenizer vocabulary, and the model is adapted accordingly. \<EOU\> is added via tokenizer extension.
The model’s output embedding layer is resized to include the new token.
Fine-tuning is performed so the model learns to emit <EOU> as a distinct symbol.

##### Add custom token

```
processor.tokenizer.add_tokens(["<EOU>"])
```
##### Resize embeddings for new token

```
model.resize_token_embeddings(len(processor.tokenizer))
```
```
for input_id in processor.tokenizer('<EOU>')['input_ids']:
    print(input_id, processor.tokenizer.decode(input_id))
```
```
50257 <|startoftranscript|>
50362 <|notimestamps|>
51864 <EOU>
50256 <|endoftext|>
```

#### Advantages:

* Clear and consistent representation of utterance boundaries.
* Easier for the model to learn EOU as a discrete semantic unit.
* Better alignment with downstream tasks (e.g., segmentation, dialogue systems).

#### Limitations:

* Requires modification of tokenizer and model head.
* Slightly more complex training setup and hyper-parameter tuning.
* Requires careful initialization to avoid destabilizing pretrained weights.

## Model Fine-tuning
We preserve casing and basic punctuation in the training data during fine-tuning, as removing them can significantly disrupt the learned weight distribution. From prior experience, we observed that Whisper is trained on text that retains both punctuation and case information; altering this format can negatively impact performance and model stability.

We initially adopted a straightforward approach for incorporating <EOU> into the training pipeline by treating it as part of the transcript and fine-tuning the model accordingly. To prevent overfitting, we experimented with common regularization techniques such as encoder freezing and dropout.

We observe that encoder freezing provides some stability benefits in Approach 1 (where <EOU> is treated as text), as it helps retain pretrained representations while learning simple sequence patterns. However, in Approach 2 (where <EOU> is introduced as a new token), encoder freezing is detrimental. In this setting, the model requires greater flexibility to adapt both acoustic and linguistic representations to the modified output space, and freezing restricts this adaptation.

Overall, these regularization strategies did not yield consistent improvements. In fact, we observed a significant increase in Word Error Rate (WER) compared to the baseline, indicating degraded transcription performance. A likely reason is that the introduction of <EOU> increases sequence complexity and shifts the pretrained distribution. When combined with encoder freezing, the model is unable to adequately adapt its representations, while additional dropout further weakens the learning signal. As a result, the model struggles to align speech with the modified label space, leading to suboptimal predictions.

It is also important to note that our experiments were conducted on the relatively clean and domain-specific LibriSpeech dataset. In such settings, aggressive regularization (e.g., dropout or encoder freezing) can lead to underfitting rather than improved generalization. These techniques are typically more effective in diverse or noisy datasets, where overfitting is a greater concern.

To address this, We explored strategies to mitigate underfitting and stabilize training. This included:

* Reducing the learning rate, allowing more gradual adaptation to the modified label distribution
* Adjusting training hyperparameters (e.g., batch size, gradient accumulation) to improve optimization stability
* Allowing full model updates instead of strict encoder freezing

These adjustments helped restore stable training dynamics and achieve reasonable WER performance, while still enabling the model to learn \<EOU\> patterns.

To ensure stable and effective training, we apply **weight decay** as a regularization mechanism, preventing excessive deviation from pretrained representations. In addition, we use **gradient clipping** and **learning rate warm-up** to stabilize optimization, particularly when adapting the model to modified targets such as \<EOU\> tokens.

Together, these techniques provide stable training and controlled adaptation, which is critical when fine-tuning Whisper on relatively limited and domain-specific data.

We further explored data augmentation strategies. Spectral augmentation (SpecAugment) can improve robustness by masking time and frequency regions, and is commonly effective in ASR training. Additionally, background noise augmentation (e.g., using MUSAN corpus) can enhance generalization to noisy environments. However, for this task, we did not apply noise augmentation, as evaluation is performed on a single clean test set; introducing noise could bias the model away from the target distribution and negatively impact performance.

## Results

### Report
| **Model**   | **Remarks**                                                                                                                       | **Test-Clean** WER(%) | EOU F1-Score |
|-------------|-----------------------------------------------------------------------------------------------------------------------------------|-----------------------|--------------|
| base.en     | base model                                                                                                                        | 3.65                  | NA           |
| model_FT1_1 | Approch 1: With dropout                                                                                                           | 8.70                  | 0.655        |
| model_FT1_2 | Approch 1: FT with systemic hyperparamemter improvement (Encoder Frozen, No dropout)                                              | 4.50                  | 0.762        |
| model_FT2_1 | Approch 2: Full FT with systemic hyperparamemter improvement mainly adapted from approch 1 learning                               | 3.81                  | 0.785        |
| model_FT2_2 | Approch 2: Full FT with systemic hyperparamemter improvement mainly adapted from approch 1 learning + On-the-fly spectral augment | 4.26                  | 0.779        |

### \<EOU\> token prediction performance
\<EOU\> prediction is evaluated as a token-level classification problem after aligning the reference and hypothesis sequences using JIWER tool.

#### Technique

First, the reference (ground truth) and hypothesis (model output) are aligned using edit distance (e.g., via jiwer). This produces token pairs where insertions, deletions, and substitutions are accounted for. For each aligned token pair (ref_token, hyp_token):

* True Positive (TP): both are \<EOU>\
* False Positive (FP): hypothesis is \<EOU\>, reference is not
* False Negative (FN): reference is \<EOU\>, hypothesis is not

Using standard formula:
```
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 Score = 2 × (Precision × Recall) / (Precision + Recall)
```

F1-score is preferred because \<EOU>\ tokens are sparse, making accuracy less reliable.

#### Why alignment-based evaluation

In ASR systems, the hypothesis often differs from the reference due to:

Insertions (extra words)
Deletions (missing words)
Shifts in token positions

For example:

```
REF: A B <EOU> C D
HYP: A B C <EOU> D
```

Here, in this case the \<EOU\> is correct but shifted.

So we can see that index-based comparison would mark it wrong but alignment-based comparison correctly matches it. Thus, alignment ensures that \<EOU\> tokens are evaluated based on semantic correspondence of spoken audio rather than exact position, leading to a fair and robust evaluation of this token.

#### Note on EOU Token Realization using Approch2

Although Approach 2 introduces \<EOU\> as an explicit token, we observe that the model does not consistently emit this token during inference. Instead, it often represents utterance boundaries implicitly through patterns such as extra spacing or pauses in the generated text. We observe double space often that can be cobverted to the \<EOU\>. 

This suggests that the model learns latent boundary representations aligned with acoustic and linguistic cues, rather than strictly relying on the explicit \<EOU\> symbol. Despite this behavior, the approach still achieves the best EOU F1-score, indicating that boundary information is effectively captured, even if not always expressed via the intended token.

## Summary
We evaluate multiple fine-tuning strategies for integrating \<EOU\> into Whisper, comparing both transcription quality (WER) and EOU prediction performance (F1-score).

The baseline Whisper model achieves a WER of 3.65% on the test-clean set. Introducing \<EOU\> with Approach 1 (naïve regularization using dropout and encoder freezing) leads to a significant degradation in performance (WER: 8.70%), indicating underfitting and poor adaptation to the modified label space.

By moving to full fine-tuning with improved hyperparameters, performance recovers substantially (WER: 4.50%, EOU F1: 0.762), highlighting the importance of allowing the model to adapt its full capacity.

Further improvements are observed with Approach 2 (explicit \<EOU\> token addition), which achieves WER: 3.81% and the best EOU F1-score of 0.785. This demonstrates that treating \<EOU\> as a dedicated token provides a more consistent and learnable representation of utterance boundaries.

Finally, incorporating on-the-fly spectral augmentation slightly reduces transcription accuracy (WER: 4.26%) without improving EOU performance, suggesting that augmentation is less beneficial in this clean, domain-specific setting.


## Files attached

| File name                  | Function                         |
|----------------------------|----------------------------------|
| Data_prep_colab.ipynb      | Data preparation.Tested on Colab |
| Whisper_ft_approch_1.ipynb | Approch 1 Finetuning notebook    |
| Whisper_ft_approch_2.ipynb | Approch 2 Finetuning notebook    |
| WER_Fresh_notebook.ipynb   | WER and EOU performance          |

### Demo video
* **demo_video_1**: A colab demo that captures audio from microphone and do the recognition (Broken)
* **demo_video_2**: Notebook demo, where my voice was recorded and uploaded on the notebook and then simulates streaming with two approchaes we mentioned in the report. *I request to see this first.* Code adapted from this repo whisper-realtime: [Link](https://github.com/davabase/whisper_real_time)  

