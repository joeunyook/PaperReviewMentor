"""Check the abstention gate (config.GATE and config.SHORT_QUERY) on labelled on-topic and off-topic calibration queries.
These queries are separate from the evaluation queries in data/eval.

    python scripts/calibrate_gate.py
"""
from papermentor.retrieval.retriever import Retriever

ON_TOPIC = [
    "offline reinforcement learning benchmarks", "diffusion model distillation", "LLM jailbreak attacks and defenses",
    "graph neural network expressivity", "in-context learning theory", "vision transformer pruning",
    "protein structure generation", "federated learning privacy", "mixture of experts routing",
    "long-context language model evaluation", "neural ODE", "test-time adaptation", "RLHF reward hacking",
    "speculative decoding", "AI peer review",
    "LoRA", "GNN", "jailbreak", "RLHF", "MoE", "CLIP", "VAE", "RL", "diffusion", "transformers", "offline RL",
    "model merging", "LLM agents", "deep learning",
]
OFF_TOPIC = [
    "best pizza restaurants in Toronto", "how to file Ontario income tax", "history of the Roman empire",
    "knitting patterns for beginners", "used car prices in 2024", "Shakespeare sonnet analysis",
    "marathon training plan", "how to care for a cactus", "NHL playoff schedule", "wedding dress styles",
    "mortgage interest rates Canada", "medieval castle architecture", "Taylor Swift concert tickets",
    "how to bake sourdough bread",
    "pizza", "hello", "weather today", "stock prices", "football", "recipe", "Toronto", "love", "Canada",
    "how are you", "movie recommendations", "banana bread", "best laptop to buy",
]

retriever = Retriever.load()
correct = 0
for label, queries in (("ON ", ON_TOPIC), ("OFF", OFF_TOPIC)):
    for query in queries:
        vector, mode = retriever.encoder.encode_query(query)
        best_cos = float((retriever.vectors @ vector).max())
        best_bm25 = float(retriever.bm25.scores(query).max())
        answers = retriever.answerable(query, best_cos, best_bm25, mode)
        correct += answers == (label == "ON ")
        print(f"{label} cos {best_cos:.3f}  bm25 {best_bm25:5.1f}  {'answer ' if answers else 'abstain'}  {query}")
print(f"\nGate accuracy: {correct}/{len(ON_TOPIC) + len(OFF_TOPIC)}")
