# Generative AI — LLM Fundamentals

These are the questions that separate senior GenAI engineers from people who just used the OpenAI API.

---

## 1. Transformer Architecture

**Q: Explain the Transformer architecture. What is self-attention?**
> 🔴 Hard — expected at L6+ and any GenAI-focused role

**Answer:**

The Transformer (Vaswani et al., 2017 — "Attention Is All You Need") replaced RNNs with a fully attention-based architecture.

**Core components:**

```
Input Tokens
     ↓
Token Embeddings + Positional Encodings
     ↓
[N × Transformer Block]
  ├─ Multi-Head Self-Attention
  ├─ Add & Norm (Residual connection)
  ├─ Feed-Forward Network (2 linear layers + ReLU)
  └─ Add & Norm
     ↓
Output (logits over vocabulary)
```

**Self-Attention — the key mechanism:**

```python
import numpy as np

def self_attention(Q, K, V, mask=None):
    """
    Q (Query), K (Key), V (Value) — all derived from same input via learned weights.
    
    Intuition: Each token "queries" all other tokens to decide how much to attend to them.
    """
    d_k = Q.shape[-1]
    
    # Scaled dot-product attention
    scores = Q @ K.T / np.sqrt(d_k)   # scale prevents vanishing gradients
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)  # causal masking in GPT
    
    weights = softmax(scores)   # attention distribution over all tokens
    
    return weights @ V          # weighted sum of values
```

**Why "multi-head"?** Run attention h times with different weight matrices → model learns to attend to different aspects simultaneously (syntax, semantics, coreference).

**Positional encodings:** Transformers have no inherent order sense. Sinusoidal (original) or learned (BERT, GPT) encodings inject position information.

---

## 2. GPT vs BERT — Encoder vs Decoder

**Q: What's the difference between GPT and BERT?**
> 🟡 Medium

| | BERT (Encoder-only) | GPT (Decoder-only) |
|---|---|---|
| **Masking** | Bidirectional (sees full context) | Causal (left-to-right only) |
| **Pre-training** | Masked Language Model + Next Sentence Prediction | Next token prediction |
| **Use case** | Classification, NER, Q&A (understanding) | Text generation, chat, completion |
| **Fine-tuning** | Add task head on [CLS] token | Fine-tune or prompt |
| **Examples** | BERT, RoBERTa, DeBERTa | GPT-4, Claude, Llama |

**Why does GPT use causal masking?**
During training it predicts the next token. If it could see future tokens, it would trivially copy them. Causal masking enforces learning from context only.

---

## 3. Tokenisation

**Q: What is tokenisation? Why does it matter for LLM applications?**
> 🟡 Medium

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")   # GPT-4 tokeniser
tokens = enc.encode("Hello, world!")
print(tokens)         # [9906, 11, 1917, 0]
print(len(tokens))    # 4

# "LLM" can be 1 or 3 tokens depending on the tokeniser
# GPT-4 context window = ~128K tokens
# Rule of thumb: 1 token ≈ 0.75 words (English)
# Code and non-English text are less efficient
```

**Why it matters:**
- Token count drives API cost and latency
- Tokens ≠ words → surprising model behaviour at token boundaries
- Numbers are tokenised oddly: "1234567" might be 3+ tokens → model struggles with arithmetic
- Context window is in tokens, not words

---

## 4. RLHF — Reinforcement Learning from Human Feedback

**Q: How is ChatGPT / Claude trained? What is RLHF?**
> 🔴 Hard

**Three stages:**

```
Stage 1: Supervised Fine-Tuning (SFT)
  - Pre-trained model fine-tuned on high-quality human-written conversations
  - Teaches the base format of helpful responses

Stage 2: Reward Model Training
  - Show human labellers pairs of model outputs
  - They rank which response is better
  - Train a reward model to predict human preferences (score 0-1)

Stage 3: PPO (Proximal Policy Optimisation)
  - Fine-tune the SFT model using RL
  - Reward signal = Reward Model score - KL penalty (prevents drifting too far from SFT)
  - Model learns to generate responses humans prefer
```

**DPO (Direct Preference Optimisation)** — newer approach: skips the RL step entirely, fine-tunes directly on preference pairs. Simpler, more stable, increasingly preferred.

---

## 5. Hallucination

**Q: Why do LLMs hallucinate? How do you mitigate it in production?**
> 🟡 Medium — very commonly asked

**Why it happens:**
- LLMs predict the most statistically likely next token — they don't "look up" facts
- Training data has factual errors and contradictions
- Models are trained to sound confident and fluent
- No mechanism to say "I don't know" without explicit training

**Mitigation strategies:**

```python
# 1. RAG — ground model in retrieved facts (most effective)
# See rag-document-qa project

# 2. Prompt-level mitigation
prompt = """Answer based ONLY on the provided context. 
If the answer is not in the context, say "I don't have enough information."

Context: {context}
Question: {question}"""

# 3. Temperature = 0 for factual tasks
response = client.chat.completions.create(
    model="gpt-4",
    temperature=0,   # deterministic, less creative, more grounded
    messages=[...]
)

# 4. Self-consistency — sample multiple responses, take majority
# 5. Citations — force model to quote source text
# 6. Fact-checking layer — post-process with verification model
```

---

## 6. Context Window & Long-Context Handling

**Q: How do you handle documents longer than the context window?**
> 🟡 Medium

**Options:**

```
1. Chunking + RAG (retrieval)  ← most practical
   - Split doc into chunks, embed, retrieve relevant ones
   - Only send relevant chunks to the model

2. Sliding window / recursive summarisation
   - Process doc in overlapping windows
   - Summarise each, then summarise summaries

3. Map-Reduce (LangChain)
   - Map: summarise each chunk independently
   - Reduce: combine summaries into final answer

4. Use a long-context model (GPT-4 128K, Claude 200K, Gemini 1M)
   - But: "lost in the middle" problem — models forget information in the middle of long contexts
```

---

## 7. Temperature, Top-p, Top-k

**Q: What do temperature, top-p, and top-k control?**
> 🟢 Easy — but follow-ups go deep

```python
# Temperature: controls randomness
# temperature = 0   → always pick highest probability token (deterministic)
# temperature = 1   → sample from probability distribution as-is
# temperature > 1   → more random/creative
# temperature < 1   → more focused/conservative

# Top-k: at each step, sample only from top k most likely tokens
# top_k = 40 → only consider 40 candidates

# Top-p (nucleus sampling): sample from smallest set of tokens whose
# cumulative probability ≥ p
# top_p = 0.9 → sample from tokens that together make up 90% of probability mass
# Adaptive: more candidates when distribution is flat, fewer when peaked

# For production:
# Factual tasks:  temperature=0, top_p=1
# Creative tasks: temperature=0.7-1.0, top_p=0.9
# Code generation: temperature=0.2, top_p=0.95
```

---

## 8. Embedding Models

**Q: What are embeddings? How do you choose an embedding model?**
> 🟡 Medium

```python
from openai import OpenAI

client = OpenAI()

# Generate embedding
response = client.embeddings.create(
    model="text-embedding-3-small",   # 1536-dim, cheap
    input="Customer churn prediction"
)
embedding = response.data[0].embedding   # list of 1536 floats

# Similarity: cosine similarity between embeddings
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

**Choosing embedding models:**
| Model | Dimensions | Use case |
|---|---|---|
| `text-embedding-3-small` | 1536 | Cost-sensitive RAG |
| `text-embedding-3-large` | 3072 | High accuracy RAG |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Local/offline, fast |
| `BAAI/bge-large-en-v1.5` | 1024 | State-of-art open source |

**Key insight:** Use the same model for indexing and querying — mixing models gives meaningless comparisons.
