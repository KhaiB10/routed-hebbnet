# Architecture

`hebbnet` has three layers of ambition:

1. A practical PyTorch adapter API.
2. Local Hebbian-style updates for low-rank adapter matrices.
3. Task-free routing across multiple adapter slots.

The third layer is the main experiment.

## Single Hebbian adapter

```text
x -> frozen Linear(x) + B @ A @ x
```

The base weight is copied into a frozen buffer. The adapter has:

- `A`: a no-gradient buffer updated with a k-WTA/Oja-style local rule
- `B`: a trainable parameter that can also be updated by a local residual rule

This is useful for experimenting with local updates, but one adapter can still interfere with itself.

## Routed Hebbian adapter bank

```text
input x
  |
  v
normalize / summarize context
  |
  v
compare to learned slot keys
  |
  +-- close to old key -> reuse that slot
  |
  +-- far from old keys -> allocate a new slot if capacity remains
```

Each slot contains its own low-rank adapter:

```text
slot_i = { key_i, A_i, B_i, count_i }
```

Forward pass:

```text
output = frozen_linear(x) + selected_adapter_slot(x)
```

Update pass:

```text
route x -> slot_i
update only A_i and B_i
update key_i toward x
```

The intended effect is interference isolation. If Task A and Task B are separable in input or activation space, they can route to different slots, so Task B updates do not directly rewrite Task A's adapter.

## Why this is not a solved continual-learning system

Routing depends on representation quality. If two tasks look similar to the router but require different outputs, they may collide in the same slot. If one task is internally diverse, it may waste multiple slots. If capacity runs out, the current implementation does not yet merge, evict, or compress slots.

Those failure modes are exactly what the project needs help testing.

## Future architecture ideas

- Slot merge/compression.
- Learned router temperature.
- Confidence-based fallback to base model.
- Hybrid retrieval plus adapter routing.
- Per-layer routing instead of only input-space routing.
- PEFT-compatible transformer adapter injection.
