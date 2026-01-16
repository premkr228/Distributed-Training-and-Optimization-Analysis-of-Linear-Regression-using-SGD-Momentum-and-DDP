# Distributed-Training-and-Optimization-Analysis-of-Linear-Regression-using-SGD-Momentum-and-DDP
Project is a comprehensive experimental of how different gradient-based optimization strategies behave when training a Linear Regression model, both locally &amp; in distributed/accelerated environments. It combines theory, implementation, performance analysis, &amp; profiling, making it a strong demonstration of optimization and systems-level ML concepts.

1. Objective of the Project

The primary objective of this project is to design, implement, and analyze the behavior of different gradient-based optimization algorithms while training a Linear Regression model under varied computational settings. Specifically, the project focuses on Batch Gradient Descent, Stochastic Gradient Descent (SGD), and Gradient Descent with Momentum, examining how these optimizers differ in terms of convergence speed, stability, and computational efficiency. In addition to algorithmic comparison, the project evaluates the impact of hardware acceleration and distributed training by running experiments on CPU, GPU, and multi-GPU environments using PyTorch’s Distributed Data Parallel (DDP) framework. The study also benchmarks custom implementations against scikit-learn’s SGDRegressor and performs system-level profiling to understand memory usage and execution bottlenecks. Overall, the project aims to demonstrate how optimization strategies and computational distribution influence model performance in real-world machine learning systems.

2. Libraries and Environment Setup

This project leverages a diverse set of libraries to cover data processing, model training, visualization, distributed computing, and performance profiling. NumPy and Pandas are used for numerical computation and dataset manipulation, while Matplotlib is employed to visualize loss convergence and execution time comparisons. Scikit-learn provides preprocessing utilities such as feature scaling, train-test splitting, and a reference implementation of SGD-based regression for benchmarking. PyTorch serves as the core deep learning framework, enabling custom model construction, optimization, GPU acceleration, and distributed training through torch.distributed and DistributedDataParallel. Additionally, torch.profiler is used to analyze CPU and GPU performance at an operator level. The environment is designed to be hardware-aware, dynamically selecting between CPU, CUDA-enabled GPUs, or Apple’s MPS backend, ensuring portability across macOS, Google Colab, and Linux-based systems.

3. Dataset Selection and Rationale

Although the problem statement recommends the Boston Housing dataset, it has been deprecated in recent versions of scikit-learn due to ethical concerns. As a result, this project utilizes the NYC Rolling Sales dataset, which contains real-world property transaction data from New York City. This dataset is well-suited for regression tasks due to its continuous target variable (sale price), large scale, and diverse feature set related to property size, usage, age, and location. By using a real-world dataset with inherent noise and variability, the project ensures that the optimization algorithms are evaluated under realistic conditions rather than idealized academic datasets.

4. Data Cleaning and Preprocessing

The raw dataset undergoes extensive cleaning and preprocessing to ensure data quality and numerical stability during training. Column names are first standardized by removing extra whitespace, and the target variable, SALE PRICE, is converted to a numeric format with invalid entries coerced to missing values. Rows with zero or missing sale prices are removed to prevent skewed training. Irrelevant or non-numeric columns are dropped, retaining only meaningful features such as unit counts, square footage, year built, and geographic identifiers. All remaining columns are converted to numeric types, and rows containing missing values are eliminated. To address skewness and heteroscedasticity in housing prices, a logarithmic transformation is applied to the target variable. Finally, both features and target values are standardized using StandardScaler, which is crucial for ensuring stable and efficient convergence of gradient-based optimization algorithms. The dataset is then split into training and testing subsets, with 90% of the data used for training.

5. Visualization and Timing Utilities

To facilitate consistent analysis across experiments, the project defines reusable utility functions for visualizing loss convergence and reporting execution time. The loss plotting function generates epoch-wise Mean Squared Error curves for each optimizer and execution rank, making it easy to compare convergence behavior across CPU, GPU, and distributed settings. Another utility function prints the total training time for each configuration, allowing direct comparison of computational efficiency. These utilities abstract away repetitive plotting and logging logic, ensuring clarity and reproducibility in experimental analysis.

6. Model Definition using PyTorch

The Linear Regression model is implemented from scratch using PyTorch’s neural network module. The model consists of a single fully connected linear layer that maps input features directly to a single continuous output, representing the predicted sale price. No activation function is applied, preserving the mathematical formulation of linear regression. This minimalist design ensures that observed performance differences are attributable to optimization strategies and computational environments rather than architectural complexity.

7. Core Training Logic and Distributed Setup

The training process is encapsulated in a unified function that supports CPU execution, single-GPU acceleration, and multi-GPU distributed training. When GPU-based distributed training is enabled, PyTorch’s process group is initialized using the NCCL backend, and each process is assigned a unique GPU. The model is wrapped using DistributedDataParallel, which automatically synchronizes gradients across GPUs after each backward pass. For CPU execution, distributed features are disabled to avoid unnecessary overhead. The training loop performs forward propagation, loss computation using Mean Squared Error, backward propagation, and parameter updates using stochastic gradient descent with optional momentum. Loss values are recorded per epoch, and training time is measured to support later performance comparisons.

8. Data Loading Strategy

Efficient data loading is handled differently depending on the execution environment. In CPU-based training, a standard DataLoader with random shuffling is used. In distributed GPU training, a DistributedSampler ensures that each process receives a unique subset of the dataset, preventing data duplication across GPUs. The sampler’s epoch is reset at each training iteration to maintain proper shuffling behavior. This design guarantees correct gradient estimation and efficient parallelism in distributed settings.

9. Optimization Experiments

The project conducts a systematic evaluation of three optimization strategies. Batch Gradient Descent processes the entire training dataset in a single batch per epoch, resulting in stable but computationally expensive updates. Stochastic Gradient Descent uses mini-batches to perform more frequent updates, improving training speed at the cost of noisier convergence. Gradient Descent with Momentum introduces a velocity term that accumulates past gradients, enabling faster convergence and reduced oscillations, especially in regions with high curvature. Each optimizer is evaluated on both CPU and GPU (where available), allowing direct comparison of algorithmic and hardware effects.

10. Benchmarking with scikit-learn’s SGDRegressor

To validate the correctness and effectiveness of the custom PyTorch implementations, the project includes a benchmark using scikit-learn’s SGDRegressor. The model is configured with a constant learning rate, no regularization, and the same number of training epochs as the PyTorch models. Training time and Mean Squared Error are measured and compared, providing a trusted baseline and reinforcing the credibility of the experimental results.

11. Execution Time Comparison

Training times from all experiments are aggregated and visualized using a bar chart. This comparison highlights the computational trade-offs between CPU and GPU execution, as well as the overhead introduced by distributed training. The results demonstrate that while GPUs can significantly accelerate large workloads, their benefits may be limited for simple models like linear regression due to kernel launch and synchronization costs. This reinforces the importance of matching model complexity with appropriate hardware.

12. Performance Profiling using PyTorch Profiler

To gain deeper insight into system-level performance, PyTorch’s profiler is used to analyze CPU and GPU execution. Profiling captures operator-level execution time, memory allocation patterns, and computational bottlenecks. Due to limited support for GPU profiling on Apple’s MPS backend, detailed GPU profiling is performed primarily in CUDA-enabled environments such as Google Colab. Profiling significantly slows execution, which is expected behavior, but provides valuable diagnostic information for performance optimization and system understanding.

13. Key Learning Outcomes

Through this project, several important insights are gained. From an optimization perspective, momentum-based gradient descent consistently achieves faster and smoother convergence compared to plain SGD and batch gradient descent. From a systems perspective, distributed training introduces overhead that may outweigh its benefits for small models. From an engineering standpoint, the project demonstrates proficiency in custom training loop design, distributed computing, benchmarking, profiling, and cross-framework validation. Together, these outcomes reflect a strong understanding of both machine learning theory and practical system implementation.

14. Conclusion

This project presents a thorough experimental analysis of optimization algorithms for linear regression under varying computational environments. By combining theoretical understanding with hands-on implementation, distributed training, performance benchmarking, and profiling, the study illustrates how algorithmic choices and hardware configurations jointly influence training behavior. The work goes beyond a standard machine learning assignment, showcasing graduate-level competence in optimization, systems engineering, and empirical evaluation, and providing a solid foundation for further research or advanced machine learning applications.
