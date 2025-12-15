"""
Extended Test Prompts with Long Context Support
Includes 1-2k token prompts for stretching prefill phase
"""

from typing import List


# Long prompts for revealing prefill-decoding differences (1-2k tokens)
EXTRA_LONG_PROMPTS = [
    """You are a senior software architect designing a new cloud-native microservices platform for a large e-commerce company. The platform must handle 10 million daily active users, process 100,000 transactions per second during peak hours, and maintain 99.99% uptime.

The current monolithic architecture is causing numerous problems: deployment takes hours, scaling is inflexible, different teams cannot work independently, and the codebase has become unmaintainable with over 2 million lines of code. The database is a single PostgreSQL instance that is becoming a bottleneck.

Your task is to design a comprehensive microservices architecture that addresses these challenges. Please provide a detailed design that includes:

1. Service Decomposition Strategy: How would you break down the monolith into microservices? What principles would guide this decomposition? Consider bounded contexts from Domain-Driven Design, team autonomy, data ownership, and business capabilities. Describe at least 8-10 core services you would create.

2. Inter-Service Communication: How will services communicate with each other? Discuss synchronous vs asynchronous patterns, when to use REST vs gRPC vs message queues. What message broker would you choose (Kafka, RabbitMQ, AWS SQS) and why? How will you handle cascading failures and implement circuit breakers?

3. Data Management: Each service should own its data, but how do you handle transactions that span multiple services? Discuss the Saga pattern, eventual consistency, and how to implement distributed transactions. What databases would you use for different services (SQL vs NoSQL) and why?

4. API Gateway and Load Balancing: Design the API gateway layer. How will you handle authentication, rate limiting, request routing, and API versioning? What technology would you use (Kong, AWS API Gateway, Nginx)?

5. Service Discovery and Configuration: How will services find each other? Discuss service registries (Consul, Eureka, Kubernetes DNS). How will you manage configuration across environments (dev, staging, production)?

6. Observability and Monitoring: How will you monitor this distributed system? Design a comprehensive observability strategy including metrics (Prometheus), logging (ELK stack), and distributed tracing (Jaeger, Zipkin). How will you implement health checks and alerting?

7. Security: How will you implement authentication and authorization? Discuss OAuth 2.0, JWT tokens, mTLS for service-to-service communication, and secrets management (Vault, AWS Secrets Manager).

8. Deployment and CI/CD: Design the deployment pipeline. How will you containerize services (Docker)? What orchestration platform (Kubernetes, ECS)? How will you implement blue-green deployments, canary releases, and rollback strategies?

9. Scalability and Performance: How will you ensure each service can scale independently? Discuss horizontal vs vertical scaling, caching strategies (Redis, CDN), and database read replicas. How will you handle traffic spikes during Black Friday sales?

10. Resilience and Fault Tolerance: Design for failure. How will you implement timeouts, retries, circuit breakers, and bulkheads? What happens when a critical service goes down? How do you ensure graceful degradation?

Please provide specific technology recommendations, architectural diagrams descriptions, and trade-off analyses for each decision.""",

    """Write a comprehensive analysis of climate change covering the following topics in depth:

Introduction and Overview: Begin by explaining what climate change is, the difference between climate and weather, and the scientific consensus on anthropogenic (human-caused) climate change. Discuss the history of climate science from Eunice Foote and John Tyndall's 19th-century discoveries about greenhouse gases to modern climate models.

The Greenhouse Effect: Explain in detail how the greenhouse effect works. Describe the role of different greenhouse gases including carbon dioxide (CO2), methane (CH4), nitrous oxide (N2O), and fluorinated gases. Explain atmospheric absorption and re-radiation of infrared energy, why these particular molecules are effective at trapping heat, and how their molecular structure relates to their warming potential. Include information about global warming potential (GWP) and why some gases are more potent than others despite lower concentrations.

Sources of Greenhouse Gas Emissions: Provide a detailed breakdown of emission sources by sector: energy production (coal, oil, natural gas power plants), transportation (cars, trucks, aviation, shipping), industry (cement, steel, chemicals), agriculture (livestock, rice paddies, fertilizers), and land use changes (deforestation). Include specific percentages and discuss which sectors are growing fastest. Explain the difference between direct and indirect emissions (Scope 1, 2, and 3).

Historical Climate Data and Trends: Discuss how scientists reconstruct past climates using ice cores, tree rings, sediment layers, and coral reefs. Present data on atmospheric CO2 concentrations over the past 800,000 years (showing the dramatic spike from 280 ppm pre-industrial to over 420 ppm today). Describe temperature records from the instrumental period (1850-present) and paleoclimate proxies. Explain why current warming is unprecedented in rate and is clearly linked to human activities rather than natural cycles.

Current Observed Impacts: Document the changes already occurring: rising global average temperatures (about 1.1°C above pre-industrial), accelerating sea level rise (currently 3-4mm per year), melting glaciers and ice sheets (Greenland, Antarctica), Arctic sea ice decline, ocean warming and acidification (pH decrease of 0.1), changes in precipitation patterns, increased frequency and intensity of extreme weather events (heatwaves, droughts, floods, hurricanes), shifts in plant and animal ranges, earlier spring events, and coral bleaching.

Projected Future Impacts: Discuss climate models and their projections under different emission scenarios (RCP 2.6, 4.5, 6.0, 8.5 or SSP1-1.9 through SSP5-8.5). Describe potential impacts by 2050 and 2100 including: temperature increases of 1.5-4°C or more, sea level rise of 0.5-2 meters (with potential for several meters longer term), changes in agricultural productivity, water scarcity affecting billions of people, ecosystem disruptions and species extinctions, increased climate refugees and migration, economic costs, and potential tipping points (Amazon rainforest dieback, permafrost thaw releasing methane, Atlantic meridional overturning circulation slowdown).

Mitigation Strategies: Discuss approaches to reducing emissions: transitioning to renewable energy (solar, wind, hydro, geothermal), improving energy efficiency, electrifying transportation, developing green hydrogen and sustainable aviation fuels, carbon capture and storage (CCS), reducing deforestation and promoting reforestation, sustainable agriculture practices, changing diets (reducing meat consumption), circular economy principles, and the role of nuclear energy. Explain the concept of net-zero emissions and why achieving it by 2050 is critical.

Adaptation Measures: Describe how societies can adapt to unavoidable climate impacts: building sea walls and improving coastal defenses, developing drought-resistant crops, improving water management and storage, updating building codes for extreme weather, creating early warning systems, relocating vulnerable communities, protecting and restoring ecosystems (mangroves, wetlands), urban planning for heat (green spaces, cool roofs), and improving public health systems.

Policy and International Cooperation: Explain the role of international agreements from the 1992 Rio Earth Summit to the Paris Agreement. Discuss nationally determined contributions (NDCs), the goal of limiting warming to 1.5-2°C, climate finance for developing nations, the principle of common but differentiated responsibilities, carbon pricing mechanisms (carbon taxes, cap-and-trade), and challenges in international cooperation.

Conclude with a discussion of the urgency of action, the gap between current policies and what's needed to meet Paris Agreement goals, reasons for hope (falling renewable energy costs, growing public awareness, technological innovation), and the importance of individual, corporate, and governmental action at all levels.""",

    """Explain the complete process of modern machine learning and deep learning, from fundamental concepts to cutting-edge applications:

Part 1 - Foundations of Machine Learning:
Begin with the basic definition of machine learning as a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. Contrast this with traditional programming where rules are explicitly coded. Explain the three main paradigms: supervised learning (learning from labeled examples), unsupervised learning (finding patterns in unlabeled data), and reinforcement learning (learning through trial and error with rewards).

Discuss the fundamental machine learning workflow: problem definition, data collection, data preprocessing (handling missing values, outliers, normalization), exploratory data analysis, feature engineering, train-test split, model selection, training, evaluation, hyperparameter tuning, and deployment. Explain the bias-variance tradeoff and how it relates to overfitting and underfitting.

Part 2 - Classical Machine Learning Algorithms:
Describe key algorithms in detail: Linear Regression (for continuous prediction, least squares method, assumptions), Logistic Regression (for binary classification, sigmoid function, decision boundaries), Decision Trees (splitting criteria, entropy, information gain, pruning), Random Forests (ensemble method, bagging, feature importance), Support Vector Machines (margin maximization, kernel trick, different kernels), k-Nearest Neighbors (distance metrics, curse of dimensionality), Naive Bayes (probabilistic classifier, conditional independence assumption), and clustering algorithms like k-Means and hierarchical clustering.

Part 3 - Neural Networks and Deep Learning:
Explain the biological inspiration from neurons in the brain, then describe artificial neurons (perceptrons) with inputs, weights, bias, activation functions. Detail the architecture of feedforward neural networks: input layer, hidden layers, output layer. Explain the training process: forward propagation (computing predictions), loss functions (MSE for regression, cross-entropy for classification), backward propagation (computing gradients via chain rule), and gradient descent optimization (vanilla, momentum, Adam). Discuss activation functions: sigmoid, tanh, ReLU, Leaky ReLU, and why ReLU became popular (avoiding vanishing gradients).

Part 4 - Convolutional Neural Networks (CNNs):
Describe CNNs for computer vision tasks. Explain convolutional layers (filters/kernels, feature maps, stride, padding), pooling layers (max pooling, average pooling), and fully connected layers. Discuss key architectures: LeNet-5 (early digit recognition), AlexNet (ImageNet breakthrough 2012), VGG (deep and simple), ResNet (skip connections solving vanishing gradient), Inception (multi-scale features), EfficientNet (scaling). Explain transfer learning and fine-tuning pre-trained models.

Part 5 - Recurrent Neural Networks (RNNs) and Sequence Models:
Explain RNNs for sequential data like text and time series. Describe the recurrent connection allowing networks to maintain state. Discuss the vanishing/exploding gradient problem in vanilla RNNs. Introduce Long Short-Term Memory (LSTM) networks with gates (forget, input, output) and cell state. Describe Gated Recurrent Units (GRUs) as a simplified alternative. Explain bidirectional RNNs and encoder-decoder architectures for sequence-to-sequence tasks like machine translation.

Part 6 - Attention Mechanisms and Transformers:
Explain the attention mechanism allowing models to focus on relevant parts of input. Describe self-attention and multi-head attention. Detail the Transformer architecture (Vaswani et al., 2017): embeddings, positional encoding, encoder stack (self-attention + feedforward), decoder stack (masked self-attention + encoder-decoder attention + feedforward), and final linear + softmax layer. Explain why Transformers revolutionized NLP by enabling parallelization unlike RNNs.

Part 7 - Large Language Models:
Trace the evolution from Word2Vec embeddings to modern LLMs: BERT (bidirectional encoder, masked language modeling, pre-training and fine-tuning), GPT series (autoregressive decoder-only architecture, zero-shot and few-shot learning), T5 (text-to-text framework), and recent models like GPT-3/4, PaLM, Claude, LLaMA. Explain scaling laws, emergence of capabilities, in-context learning, and challenges like hallucination, bias, and alignment. Discuss training techniques: pre-training on massive text corpora, supervised fine-tuning (SFT), reinforcement learning from human feedback (RLHF), and constitutional AI.

Part 8 - Other Important Topics:
Generative Adversarial Networks (GANs) with generator and discriminator networks. Variational Autoencoders (VAEs) for generating new samples. Diffusion models for image generation. Graph Neural Networks for graph-structured data. Meta-learning and few-shot learning. Neural Architecture Search. Explainable AI (LIME, SHAP). Federated learning for privacy-preserving distributed training.

Part 9 - Practical Considerations:
Data preparation and augmentation techniques. Dealing with imbalanced datasets. Cross-validation strategies. Regularization techniques (L1/L2, dropout, batch normalization). Hyperparameter tuning (grid search, random search, Bayesian optimization). Model evaluation metrics (accuracy, precision, recall, F1, ROC-AUC for classification; MSE, MAE, R² for regression). Deployment considerations: model serving, latency requirements, batch vs. real-time inference, A/B testing, monitoring for drift.

Part 10 - Future Directions and Challenges:
Discuss current research frontiers: improving sample efficiency, reducing compute requirements, multimodal models, continual learning, better reasoning capabilities, AI safety and alignment, interpretability, fairness and bias mitigation, environmental impact of training large models, and the path toward artificial general intelligence (AGI)."""
]


def get_long_prompts(num_prompts: int = 3) -> List[str]:
    """
    Get long prompts (1-2k tokens) for stretching prefill phase

    Args:
        num_prompts: Number of prompts to return

    Returns:
        List of long prompts
    """
    result = []
    for i in range(num_prompts):
        result.append(EXTRA_LONG_PROMPTS[i % len(EXTRA_LONG_PROMPTS)])
    return result


def get_test_prompts_by_length(target_tokens: int, num_prompts: int = 3) -> List[str]:
    """
    Get prompts targeting a specific token count

    Args:
        target_tokens: Target token count (approximate)
        num_prompts: Number of prompts needed

    Returns:
        List of prompts
    """
    # Import from base module
    from test_prompts import SHORT_PROMPTS, MEDIUM_PROMPTS, LONG_PROMPTS, VERY_LONG_PROMPTS

    char_length = target_tokens * 4  # Rough approximation

    if target_tokens < 50:
        prompts = SHORT_PROMPTS
    elif target_tokens < 200:
        prompts = MEDIUM_PROMPTS
    elif target_tokens < 500:
        prompts = LONG_PROMPTS
    elif target_tokens < 1000:
        prompts = VERY_LONG_PROMPTS
    else:
        # For 1000+ tokens, use extra long prompts
        prompts = EXTRA_LONG_PROMPTS

    result = []
    for i in range(num_prompts):
        result.append(prompts[i % len(prompts)])

    return result


if __name__ == "__main__":
    # Test prompts
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")

    print("Testing long prompts:")
    for i, prompt in enumerate(EXTRA_LONG_PROMPTS):
        tokens = tokenizer.encode(prompt)
        print(f"\nPrompt {i+1}:")
        print(f"  Characters: {len(prompt)}")
        print(f"  Tokens: {len(tokens)}")
        print(f"  Preview: {prompt[:100]}...")
