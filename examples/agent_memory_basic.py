import torch

from hebbnet import AgentMemory


def main():
    memory = AgentMemory(dim=16)
    memory.experience(torch.randn(16), metadata={"text": "user asked about Python lists"})
    memory.experience(torch.randn(16), metadata={"text": "user asked about motorcycle repair"})

    query = torch.randn(16)
    print(memory.recall(query).shape)
    print(memory.recall_with_metadata(query, top_k=2))


if __name__ == "__main__":
    main()
