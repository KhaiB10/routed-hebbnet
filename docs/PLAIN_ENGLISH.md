# hebbnet in plain English

This guide is for the person who opens the repo and thinks:

> I do not know what Hebbian LoRA is, but I am willing to keep reading if nobody attacks me with a Greek letter.

Welcome. You are safe here.

## The problem

Modern AI models are very good at learning, but they can be awkward after deployment.

If the model gets something wrong, your options are usually annoying:

- Retrain the whole thing.
- Fine-tune it and risk messing up something it already knew.
- Store the correction somewhere else and hope retrieval finds it later.

`hebbnet` experiments with a fourth idea:

> Keep the big model frozen, then attach small memory-like adapters that learn corrections locally.

Think of the base model like a giant factory machine. You do not rebuild the factory because one lever needs a better label. You add a small, clear, useful note right where the mistake happens.

## The cast of characters

### `adapt()`

Plain-English job:

> Give an existing PyTorch model a correction notebook.

Code:

```python
model = adapt(model)
model.remember(x, label=correct_class)
```

Analogy:

Your model is a chef. It made the soup too salty. `adapt()` does not send the chef back to culinary school. It adds a sticky note:

> For this kind of soup, less salt next time.

What it actually does:

`adapt()` finds `nn.Linear` layers, replaces them with small adapter-wrapped versions, and returns a model with `.remember()`. When you call `.remember()`, the base weights stay frozen while adapter weights update.

Honest limitation:

Right now, classification corrections mainly target the final adapted layer. It is a practical first version, not a magic wand.

## `HebbianLoRALayer`

Plain-English job:

> Add one small low-rank memory patch to a neural network layer.

Analogy:

Imagine a library book with a transparent sticky note over one paragraph. The original paragraph is still there. The sticky note adds a correction without rewriting the book.

What it actually does:

It computes:

```text
original layer output + small adapter output
```

The original layer is frozen. The adapter has two small matrices:

- `A`: updated by a local Hebbian/Oja-style rule
- `B`: updated by a small local residual correction when a target is provided

Tiny joke:

The base model is the marble statue. The adapter is a Post-it note. Some museums would be upset by this, but PyTorch allows it.

Honest limitation:

One adapter can still interfere with itself. If every correction goes onto the same sticky note, eventually the note becomes soup.

## `RoutedHebbianLoRALayer`

Plain-English job:

> Give the model a notebook with tabs instead of one messy page.

Analogy:

Picture a workshop with labeled drawers:

- motorcycle bolts
- fishing hooks
- aerospace parts
- mystery cables you swear you will organize someday

When something new arrives, you do not throw it into the nearest drawer and pray. You compare it to what is already there. If it is different enough, it gets its own drawer.

That is the routed adapter idea.

What it actually does:

Each slot has:

```text
slot = routing key + A adapter + B adapter + usage count
```

When an input arrives:

1. The router compares it to existing slot keys.
2. Familiar inputs reuse the closest slot.
3. Novel inputs can allocate a new slot.
4. Only the selected slot updates.

Why this matters:

If Task A and Task B use different slots, Task B updates do not directly rewrite Task A's adapter. That is the core experiment.

Honest limitation:

The router is only as good as the representation it sees. If two different tasks look similar, they can collide in the same slot. If one task looks too diverse, it can waste slots. This is why the repo asks people to find failure cases.

## `AgentMemory`

Plain-English job:

> Give a local AI assistant a memory drawer.

Analogy:

A chatbot without memory is like someone who greets you every morning with:

> Nice to meet you. What is your name? Also, what is a bicycle?

`AgentMemory` stores embeddings and metadata so a local agent can recall related past context.

Code:

```python
memory = AgentMemory(dim=512)
memory.experience(embedding, metadata={"text": "user asked about Python lists"})
matches = memory.recall_with_metadata(query_embedding)
```

What it actually does:

- Normalizes embeddings.
- Stores novel experiences.
- Filters duplicates.
- Retrieves similar memories.
- Saves and loads memory from disk.

Honest limitation:

This is not a production vector database. It is a small local memory primitive for experiments, prototypes, and agents that live close to the metal.

## `patch_model()` and `patch_model_routed()`

Plain-English job:

> Walk through a model and replace eligible layers with adapter versions.

Analogy:

You bought a house. Every light switch works, but you want smart dimmers. These functions walk room by room and swap the switches without rebuilding the house.

What they actually do:

- `patch_model()` replaces `nn.Linear` layers with `HebbianLoRALayer`.
- `patch_model_routed()` replaces `nn.Linear` layers with `RoutedHebbianLoRALayer`.

Honest limitation:

They only patch `nn.Linear` layers. Some transformer models use custom projection layers, so not every model will be patched automatically.

## Benchmarks

Plain-English job:

> Make the idea falsifiable.

The benchmark scripts are not trophies. They are more like a scale in the garage. If the number changes, we can talk. If it does not, we stop bragging and fix the thing.

Current result from the easy synthetic ablation:

```text
single   forgetting=  20-25
routed   forgetting=   0.000
random   forgetting=  10-15
task_id  forgetting=   0.000
```

What this means:

On a simple benchmark where two task clusters are clearly separable, routed slots behave like the oracle task-ID setup.

What this does not mean:

It does not mean hebbnet solves continual learning. It means the routing mechanism works in the toy case it was designed to test.

## The philosophy

This repo tries to be humble in public and ambitious in private.

The ambition:

> Maybe small, local, routed adapter memories can make deployed models easier to correct.

The humility:

> Maybe this breaks immediately on harder benchmarks. If so, good. Now we learned something.

## How to read this project

If you are new:

- Run the quickstart.
- Read `README.md`.
- Read this file.
- Try `examples/adapt_mlp.py`.

If you are technical:

- Read `hebbnet/routed.py`.
- Run `benchmarks/ablations.py`.
- Add a baseline.
- Find a failure case.

If you are skeptical:

Perfect. You are exactly who this repo needs.

Open an issue. Bring receipts.
