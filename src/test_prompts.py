"""
Test prompts for LLM inference testing
"""

from typing import List


# Various test prompts of different complexities
SHORT_PROMPTS = [
    "Explain machine learning in simple terms.",
    "What is Python programming?",
    "Describe the solar system.",
    "How does photosynthesis work?",
    "What is artificial intelligence?",
]

MEDIUM_PROMPTS = [
    "Explain the concept of machine learning and its applications in modern technology. "
    "Discuss how neural networks work and why they are important for AI development.",

    "Write a detailed explanation of how the internet works, including the role of "
    "protocols like TCP/IP, HTTP, and DNS. Explain what happens when you type a URL "
    "into your browser.",

    "Describe the process of photosynthesis in plants. Include the chemical equations "
    "involved and explain why this process is crucial for life on Earth.",

    "Explain quantum computing and how it differs from classical computing. Discuss "
    "the concept of qubits and quantum superposition.",

    "Describe the human immune system and how it protects the body from pathogens. "
    "Include information about white blood cells and antibodies.",
]

LONG_PROMPTS = [
    "You are a senior software engineer tasked with designing a scalable microservices "
    "architecture for an e-commerce platform. The platform needs to handle millions of "
    "users, support real-time inventory management, process payments securely, and provide "
    "personalized recommendations. Describe the architecture you would design, including "
    "the services you would create, how they would communicate, what databases you would "
    "use, and how you would ensure high availability and fault tolerance. Also discuss "
    "how you would implement caching, load balancing, and monitoring.",

    "Write a comprehensive guide on climate change, covering the following topics: "
    "the greenhouse effect and how it works, the main greenhouse gases and their sources, "
    "historical climate data and trends, current scientific consensus, projected impacts "
    "on ecosystems and human societies, mitigation strategies including renewable energy "
    "and carbon capture, adaptation measures, and the role of international cooperation. "
    "Support your explanation with scientific evidence and explain complex concepts in "
    "accessible terms.",

    "Explain the history and evolution of artificial intelligence from its inception in "
    "the 1950s to the present day. Discuss major milestones including the Dartmouth Conference, "
    "the AI winters, the resurgence with machine learning, and the recent breakthroughs in "
    "deep learning. Cover different approaches to AI including symbolic AI, expert systems, "
    "neural networks, and reinforcement learning. Explain how modern large language models "
    "work and discuss their capabilities and limitations. Finally, address ethical considerations "
    "and future directions for AI research.",

    "Describe the process of protein synthesis in cells, starting from DNA in the nucleus "
    "to the formation of functional proteins. Explain transcription and translation in detail, "
    "including the roles of mRNA, tRNA, ribosomes, and various enzymes. Discuss how genetic "
    "mutations can affect protein structure and function, and explain the concept of gene "
    "expression regulation. Include information about post-translational modifications and "
    "protein folding. Relate this to diseases caused by protein misfolding.",

    "You are writing a technical report on blockchain technology. Explain what blockchain is, "
    "how it works at a technical level including concepts like distributed ledgers, consensus "
    "mechanisms (Proof of Work, Proof of Stake), cryptographic hashing, and smart contracts. "
    "Discuss various applications beyond cryptocurrency, such as supply chain management, "
    "digital identity, and decentralized finance. Address scalability challenges, energy "
    "consumption concerns, and regulatory issues. Compare different blockchain platforms "
    "like Bitcoin, Ethereum, and newer alternatives.",
]

VERY_LONG_PROMPTS = [
    "You are an experienced data scientist preparing a detailed tutorial on building and "
    "deploying machine learning models in production. Your tutorial should cover the entire "
    "ML lifecycle: problem definition and data collection, exploratory data analysis and "
    "visualization, feature engineering and selection, model selection and training, "
    "hyperparameter tuning and cross-validation, model evaluation using appropriate metrics, "
    "handling imbalanced datasets, deployment strategies (batch vs real-time), model serving "
    "infrastructure, monitoring for model drift, A/B testing, and continuous integration/continuous "
    "deployment for ML systems. Include best practices for each stage, common pitfalls to avoid, "
    "and recommendations for tools and frameworks. Discuss the differences between deploying "
    "traditional ML models versus deep learning models, and address considerations for edge "
    "deployment and federated learning. Also cover MLOps principles and how to establish "
    "reproducibility and version control for ML experiments. " * 2,
]


def get_test_prompts(target_length: int = 100, num_prompts: int = 3) -> List[str]:
    """
    Get test prompts of approximately target length

    Args:
        target_length: Target approximate token length (rough estimate)
        num_prompts: Number of prompts to return

    Returns:
        List of prompts
    """
    # Rough mapping: target_length -> prompt category
    # Assuming ~4 characters per token on average
    char_length = target_length * 4

    if char_length < 200:
        prompts = SHORT_PROMPTS
    elif char_length < 800:
        prompts = MEDIUM_PROMPTS
    elif char_length < 2000:
        prompts = LONG_PROMPTS
    else:
        prompts = VERY_LONG_PROMPTS

    # Return requested number of prompts (cycle if needed)
    result = []
    for i in range(num_prompts):
        result.append(prompts[i % len(prompts)])

    return result


if __name__ == "__main__":
    # Test the function
    print("Short prompts (target: 50 tokens):")
    for p in get_test_prompts(50, 3):
        print(f"  - {p[:100]}... ({len(p)} chars)")

    print("\nMedium prompts (target: 200 tokens):")
    for p in get_test_prompts(200, 3):
        print(f"  - {p[:100]}... ({len(p)} chars)")

    print("\nLong prompts (target: 500 tokens):")
    for p in get_test_prompts(500, 3):
        print(f"  - {p[:100]}... ({len(p)} chars)")
