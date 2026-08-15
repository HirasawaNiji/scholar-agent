# A CONVERGENCE ANALYSIS OF ADAPTIVE OPTIMIZ-ERS UNDER FLOATING-POINT QUANTIZATION

Xuan Tang∗

School of Computing and Data Science

The University of Hong Kong

xuantang8@connect.hku.hk

Jichu Li∗

School of Statistics

Renmin University of China

lijichu52@gmail.com

Difan Zou

School of Computing and Data Science & Institute of Data Science

The University of Hong Kong

dzou@hku.hk

# ABSTRACT

The rapid scaling of large language models (LLMs) has made low-precision training essential for reducing memory, improving efficiency, and enabling larger models and datasets. Existing convergence theories for adaptive optimizers, however, assume all components are exact and neglect hardware-aware quantization, leaving open the question of why low-precision training remains effective. We introduce the first theoretical framework for analyzing the convergence of adaptive optimizers, including Adam and Muon, under floating-point quantization of gradients, weights, and optimizer states (e.g., moment estimates). Within this framework, we derive convergence rates on smooth non-convex objectives under standard stochastic gradient assumptions, explicitly characterizing how quantization errors from different components affect convergence. We show that both algorithms retain rates close to their full-precision counterparts provided mantissa length scales only logarithmically with the number of iterations. Our analysis further reveals that Adam is highly sensitive to weights and second-moment quantization due to its reliance on $\beta _ { 2 }  1 ,$ , while Muon requires weaker error control and is thus potentially more robust. These results narrow the gap between empirical success and theoretical understanding of low-precision training methods. Numerical experiments on synthetic and real-world data corroborate our theory.

# 1 INTRODUCTION

The rapid scaling of large language models (LLMs) has made low-precision training indispensable for modern deep learning. By reducing memory usage and improving computational efficiency, low-precision formats such as bfloat16 (BF16) and FP8 enable training with larger models and datasets on contemporary hardware accelerators (Peng et al., 2023; Fishman et al., 2025). The introduction of FP8 in Nvidia’s Hopper GPU architecture (NVIDIA, 2022; Micikevicius et al., 2022) further cements its role as a practical datatype for the next generation of LLM training. In practice, numerous frameworks now leverage mixed- or low-precision formats to quantize gradients, weights, and optimizer states (Liu et al., 2024; 2025), showing that aggressively quantized training can scale to trillion-token workloads without loss of accuracy.

Despite its empirical success, a rigorous theoretical understanding of quantization, particularly for adaptive optimizers like Adam (Kingma, 2014) with decoupled weight decay (Loshchilov & Hutter, 2019) and Muon (Jordan et al., 2024), which are widely used in practice, remain largely underdeveloped. Existing theoretical work on the non-convex optimization analysis under quantization has primarily focused on Stochastic Gradient Descent with quantized gradients (QSGD) (Alistarh et al., 2017). For example, Jiang & Agrawal (2018) established $\mathcal { O } ( 1 / T ^ { 1 / 4 } )$ convergence under un-

biased quantization, while error-feedback mechanisms (Karimireddy et al., 2019) were later introduced to handle biased quantization with the same guarantees. Extensions to QSGD and Quantized SGDM with error feedback have been analyzed in various settings (Tang et al., 2019; Zheng et al., 2019; Koloskova et al., 2020), again achieving $\mathcal { O } ( 1 / T ^ { 1 / 4 } )$ rates. More recent efforts target Quantized Adam (Chen et al., 2021; Modoranu et al., 2024; Ozkara et al., 2025). Chen et al. (2021) proved convergence of Adam with quantized gradients and weights under error feedback achieves $\mathcal { O } ( 1 / T ^ { 1 / 4 } )$ , but the method requires storing error terms for every parameter, which is memoryintensive and impractical for modern low-precision LLM training. Modoranu et al. (2024) reduced this cost by compressing error feedback with unbiased compression, proving $\mathcal { O } ( 1 / T ^ { 1 / 4 } )$ convergence for Adam with quantized gradients. Ozkara et al. (2025) further explored stochastic rounding (SR) as a mechanism for mitigating numerical errors in low-precision training, providing analyses of implicit regularization and convergence of Adam under SR; however, their analysis omits optimizer state quantization or practical floating-point formats, which are increasingly central to low-bit LLM optimization (Dettmers et al., 2021; Xi et al., 2025; Fishman et al., 2025). This leaves a critical gap: practical low-bit training crucially involves the quantization of optimizer states (e.g., momentum and second-moment estimates), a component these analyses omit. Furthermore, these studies often rely on assumptions like unbiased quantization or error-feedback mechanisms that are not consistent with modern large-scale LLM training. Consequently, the community lacks a theoretical framework to explain the robust convergence observed when adaptive optimizers are quantized in all components during LLM training.

This paper. The objective of this work is to develop the convergence analysis of adaptive optimization algorithms with a more practical quantization configuration. In particular, we develop the first analytical framework for quantized adaptive optimizers under floating-point quantization. More importantly, following the practical configuration (Liu et al., 2024), our framework explicitly models the quantization of all key components: gradients, weights, momentum, and second moments. We then establish convergence guarantees for both Adam and Muon optimizers, expressing the results as a function of the quantization errors in these components. This clearly reveals how each type of error individually affects convergence. Crucially, rather than relying on unbiased quantization assumptions or storing per-parameter error feedback, we require only relative error control, which aligns with the behavior of standard floating-point formats (FP32 → BF16 or FP8; Section 3, Figure 5, 6, 10, 11; see also (Kuzmin et al., 2022)).

We then summarize the main contributions of this work as follows:

• We introduce a rigorous analytical framework for adaptive optimizers under hardware-aware lowprecision training, explicitly modeling the quantization of weights, gradients, and optimizer states (Section 3). Unlike prior works that rely on unbiased quantization assumptions or error-feedback mechanisms, which are impractical in large-scale LLM training, we adopt a relative error model (Assumption 3.1) that faithfully captures the behavior of floating-point quantization. This facilitates a formal and rigorous convergence analysis for quantized adaptive optimization algorithms that closely align with real-world implementations.   
• We provide the first convergence guarantees for quantized Adam (Theorem 4.5) and Muon (Theorem 4.6) on smooth non-convex objectives under the relative error quantization model (Assumption 3.1), which closely reflects the behavior of floating-point quantization. Our analysis shows that both methods attain the same convergence rates as their full-precision counterparts (Defossez ´ et al., 2022; Shen et al., 2025), provided the mantissa length increases only logarithmically with the number of iterations, which is consistent with practical hardware precision.   
• Our analysis in Theorems 4.5 and 4.6 precisely characterizes how quantization errors in different components impact convergence. Notably, we show that Adam is particularly sensitive to quantization of weights and second moments due to their dependence on $\beta _ { 2 } .$ , which is typically set close to 1 for convergence in practice and theory (Figure 7) (Zhang et al., 2022). This aligns with empirical observations from Peng et al. (2023); Yu et al. (2024), where weights and second moments require slightly higher precision than gradients or the momentum. Our experiments (Figures 3, 4, 8, 9, 12) corroborate this, demonstrating graceful degradation with reduced precision and near full-precision performance at moderate mantissa lengths. In contrast, Theorem 4.6 reveals that Muon is more tolerant to quantization, requiring weaker relative error conditions (e.g., $1 / T ^ { 1 / 2 }$ versus $1 / T ^ { 2 }$ for Adam). This robustness stems from the SVD-based sign operator in

Muon, which avoids the amplification of quantization errors by the inverse square root of historical gradient variances. This theoretical insight also explains empirical findings in Liu et al. (2025) that Muon exhibits superior robustness to low-precision training compared to Adam (Figure 13).

Overall, our results narrow the gap between the empirical success of quantized adaptive training and its theoretical understanding, providing a foundation for analyzing and designing future lowprecision optimization algorithms.

Notations. Scalars are denoted by lowercase letters $( x , \ldots )$ , vectors by bold lowercase $( \mathbf { x } , \ldots )$ , and matrices by bold uppercase $( \dot { \mathbf { X } } , \hdots )$ . The i-th entry of x is $x _ { i }$ , and the $( i , j )$ -th entry of X is $X _ { i j }$ . The $\ell _ { 2 }$ norm of x is $\| \mathbf { x } \| _ { 2 } = { \sqrt { \textstyle \sum _ { i } x _ { i } ^ { 2 } } }$ , the Frobenius norm of X is $\Vert \mathbf { X } \Vert _ { F } = \sqrt { \sum _ { i , j } X _ { i j } ^ { 2 } }$ , and the nuclear norm of X is $\begin{array} { r } { \| { \bf X } \| _ { * } = \sum _ { i } \sigma _ { i } ( { \bf X } ) } \end{array}$ , where $\sigma _ { i } ( { \mathbf { X } } )$ denotes the i-th singular value. For $d \in \mathbb { N } ^ { + }$ , let $[ d ] = \{ 1 , 2 , \dots , \overset { \cdot } { d } \}$ . For real sequences $\left\{ { { a } _ { t } } \right\}$ and $\{ b _ { t } \}$ , we write $a _ { t } = O ( b _ { t } )$ if there exist constants $C , N > 0$ such that $a _ { t } \leq C b _ { t }$ for all $t \geq N ; a _ { t } = \Omega ( b _ { t } ) { \mathrm { ~ i f ~ } } b _ { t } = O ( a _ { t } ) ; a _ { t } = \Theta ( b _ { t } )$ if both $a _ { t } = O ( b _ { t } )$ and $a _ { t } = \Omega ( b _ { t } )$ ; and we use ${ \widetilde { O } } ( \cdot )$ and $\widetilde { \Omega } ( \cdot )$ to suppress logarithmic factors. The quantization operator is $\mathcal { Q } ( \cdot )$ , with $x ^ { Q }$ denoting the quantized version of x.

# 2 RELATED WORK

Adaptive Optimization. Adaptive optimizers are a key part of deep learning because they can automatically respond to changes in the data. The progression of modern adaptive optimizers began with Adagrad (Duchi et al., 2011), which scales learning rates based on the accumulated sum of past squared gradients. Despite extensive convergence analysis (Zou et al., 2019; Chen et al., 2018; Shi et al., 2020; Li & Orabona, 2019; Faw et al., 2022), its aggressive learning rate decay often leads to premature stalling. RMSProp (Hinton et al., 2012) addressed this issue by using an exponentially decaying average of squared gradients instead, a method whose convergence has also been wellstudied (Zaheer et al., 2018; De et al., 2018; Shi et al., 2020; Li et al., 2025). Adam (Kingma, 2014) then synthesized these ideas by incorporating momentum, effectively combining the adaptive learning rates of RMSProp with first-moment estimates. Its widespread success has motivated a vast body of theoretical work analyzing its convergence and implicit bias generalization under various settings (Reddi et al., 2018; Defossez et al., 2022; Zou et al., 2019; Chen et al., 2018; Zhang et al., 2022; ´ Wang et al., 2022; Guo et al., 2021; Hong & Lin, 2023; Li et al., 2023; Wang et al., 2023; Zhang et al., 2025; 2024; Zou et al., 2023; Cattaneo et al., 2024). More recently, the Muon optimizer (Jordan et al., 2024) was proposed, which leverages a matrix-based perspective for optimization, with its convergence guarantees established by concurrent works (Shen et al., 2025; Sato et al., 2025). While convergence guarantees for these methods have been established in high-precision settings, their behavior under the low-precision quantization common in modern large model training is not well understood, a gap that this paper aims to address.

Low-bit Training. As the field of deep learning continues to advance rapidly, the scale of models, particularly Large Language Models (LLMs), has grown exponentially. Low precision training (Wang et al., 2018; Wortsman et al., 2023; Liu et al., 2023; Xi et al., 2024; Liu et al., 2024) has become a prominent technique in modern deep learning, offering reductions in both computational costs and memory requirements. Mixed-precision training typically performs forward and backward passes in low-precision formats like FP16 (Micikevicius et al., 2017) or the more stable, wider-range BF16 (Kalamkar et al., 2019), while maintaining master weights and optimizer states in FP32. The advent of hardware like NVIDIA’s Hopper GPU architecture (NVIDIA, 2022) has made 8-bit floating-point (FP8) training a practical reality for further efficiency gains (Micikevicius et al., 2022; Peng et al., 2023; Xi et al., 2025; Fishman et al., 2025). Even more aggressive approaches now extend to 4-bit (FP4) training (Wang et al., 2025; Zhou et al., 2025). Especially in adaptive optimization, the optimizer states can consume as much memory as the model parameters themselves. This has motivated a class of methods that specifically compresses these states, decompressing them to a higher precision just-in-time for the weight update to save memory (Dettmers et al., 2021; Peng et al., 2023; Li et al., 2024; Fishman et al., 2025; Xi et al., 2025). Despite the empirical success of these techniques, a comprehensive theory explaining their convergence behavior remains absent. Our work addresses this gap by establishing an analytical framework that formally incorporates

quantization errors from all parts of a realistic low-bit training pipeline, from gradients and weights to the crucial optimizer states themselves.

Quantization Convergence. Most convergence guarantees for optimizers assume ideal, highprecision arithmetic, failing to account for the quantization effects inherent in modern large-scale training. Much of the existing theoretical work in this area has therefore focused on the convergence of Quantized Stochastic Gradient Descent (SGD). Early analyses established convergence rates for SGD with quantized gradients, often relying on the strong assumption of an unbiased quantizer (Alistarh et al., 2017; Jiang & Agrawal, 2018; Wen et al., 2017). To handle more practical, biased quantization schemes, subsequent work introduced error-feedback mechanisms to compensate for the quantization bias and still guarantee convergence (Karimireddy et al., 2019; Zheng et al., 2019; Tang et al., 2019; Koloskova et al., 2020). Complementing these efforts on gradient compression, another line of research has analyzed the convergence of SGD when the model weights themselves are also quantized (Markov et al., 2023). Beyond SGD, analyzing quantized adaptive optimizers is a more recent challenge. Early work in this direction includes Hou et al. (2019), which studies Adam with $\beta _ { 1 } = 0 ;$ , analyzing joint quantization of both gradients and weights in convex settings. Other studies have applied error-feedback to ensure the convergence of Adam under quantized weights and gradients in non-convex settings (Chen et al., 2021; Modoranu et al., 2024; Robert et al., 2025). However, these existing analyses for adaptive methods rely heavily on error-feedback mechanisms, which are often impractical in state-of-the-art LLM training pipelines (Xi et al., 2025; Fishman et al., 2025). Complementary work on stochastic rounding (SR) (Ozkara et al., 2025) studies a different quantization regime: SR is approximately unbiased but introduces variance, and their Adam analysis quantizes only the final weight update while assuming full-precision gradients and optimizer states (with $\beta _ { 1 } ~ = ~ 0 )$ . Such an additive-noise formulation and simplification avoid the recursive and interaction-heavy quantization error propagation that arises in adaptive optimization under realistic floating-point rounding. In contrast, our work addresses this critical gap by providing the first convergence framework for adaptive optimizers under a realistic floating-point error model that covers all components of the training process, without resorting to error-feedback or unbiasedness assumptions.

# 3 PRELIMINARIES AND PROBLEM SETUP

# 3.1 PRELIMINARIES

We begin by formalizing the quantization operator and its error properties. Our focus is on floatingpoint quantization, which is widely adopted in practice. Compared to integer quantization, floatingpoint formats achieve strictly smaller reconstruction errors due to their exponent scaling (Kuzmin et al., 2022). This explains why most large-scale low-precision training frameworks rely on floatingpoint representations, including recent FP8 and mixed-precision systems (Peng et al., 2023; Liu et al., 2024; Fishman et al., 2025).

Floating-point quantization. Let $\mathcal { Q } : \mathbb { R }  \mathbb { R }$ be a scalar quantization operator applied elementwise to vectors and matrices. We illustrate Q through the common case of quantizing from single precision (fp32) to brain floating-point (bf16). The fp32 format uses 1 sign bit, 8 exponent bits, and 23 mantissa bits (total 32 bits) (IEEE, 2019), while bf16 keeps the same sign and exponent layout but truncates the mantissa to 7 bits (Wang & Kanwar, 2019). Thus, FP32 can be written as

$$
x _ {\mathrm {f p 3 2}} = (- 1) ^ {S} \times 2 ^ {E - 1 2 7} \times (1. M _ {0: 2 2}),
$$

where S is the sign bit, E the exponent, and $M _ { 0 : 2 2 }$ the mantissa bits. Quantization discards the low-order 16 mantissa bits $M _ { 7 : 2 2 }$ , possibly with rounding or truncation. The BF16 number becomes

$$
x _ {\mathrm {b f} 1 6} = (- 1) ^ {S} \times 2 ^ {E - 1 2 7} \times \left(1. M _ {0: 6} + C \cdot 2 ^ {- 7}\right),
$$

where $C \in \{ 0 , 1 \}$ is a carry bit from rounding. Dequantization pads the truncated mantissa with zeros to recover an fp32 value. Figure 1 visualizes this process.

Relative error. The above construction implies that the quantization error satisfies

$$
\left| x _ {\mathrm {b f} 1 6} - x _ {\mathrm {f p} 3 2} \right| = \left| C \cdot 2 ^ {- 7} - 0. M _ {7: 2 2} \cdot 2 ^ {- 7} \right| \cdot 2 ^ {E - 1 2 7} \leq 2 ^ {- 7} \cdot 2 ^ {E - 1 2 7} \leq q | x _ {\mathrm {f p} 3 2} |,
$$

![](images/2a1baf6597da69e47d3f6cf7bb1c13c29f9aae906c53982ab482be7e54c6668f.jpg)  
Figure 1: Floating-point quantization from fp32 to bf16. Only the mantissa is truncated, while sign and exponent remain unchanged.

where $q = \Theta ( 2 ^ { - M } )$ and M is the mantissa length of the target format (here $M = 7$ for bf16). More generally, we assume the absence of underflow and overflow, so that the sign and exponent remain unchanged after quantization. This prevents large quantization errors and guarantees convergence of the quantization process. In practice, this assumption is well justified: low-precision LLM training commonly employs engineering techniques such as per-tensor or per-channel scaling, which ensure that post-quantization values remain within the representable range (Peng et al., 2023; Fishman et al., 2025). Under this condition, the relative quantization error decays exponentially with the number of mantissa bits—a property that is intrinsic to floating-point representations. This observation motivates the following assumption.

Assumption 3.1 (Quantization Error). Let $\mathcal { Q } : \mathbb { R }  \mathbb { R }$ be a scalar quantization operator applied elementwise. Then, for any $x \in \mathbb { R }$ , the quantization error is relatively bounded:

$$
| x ^ {Q} - x | \leq q | x |,
$$

where $q = \Theta ( 2 ^ { - M } )$ , and M is the mantissa length of the target floating-point format.

# 3.2 PROBLEM SETUP

We study stochastic optimization (3.1) with low-precision training under an analytical quantization framework shown in Figure 2. Formally, the goal is to minimize the loss:

$$
\min  _ {\mathbf {W} \in \mathbb {R} ^ {m \times n}} F (\mathbf {W}) = \mathbb {E} _ {\boldsymbol {\xi}} [ f (\mathbf {W}; \boldsymbol {\xi}) ], \tag {3.1}
$$

where W denotes the model parameters, ξ is a random variable representing the data, and $f ( \mathbf { W } ; \pmb { \xi } )$ is the sample loss. We denote $F ^ { * } = \operatorname* { i n f } _ { \mathbf { W } } F ( \mathbf { W } ) > - \infty$ as the optimal objective value.

Low-precision training framework. During training, both computation and communication are constrained by memory and bandwidth. Modern practice therefore quantizes weights, gradients, and optimizer states into lower-precision formats (e.g., BF16, FP8) to accelerate training (Peng et al., 2023; Liu et al., 2024; Fishman et al., 2025). We model this process with the analytical framework shown in Figure 2. The key steps are:

1. The master maintains full-precision weights $\mathbf { W } _ { t }$ but transmits their quantized version $\mathbf { W } _ { t } ^ { Q }$ to workers.   
2. Workers perform forward and backward passes with $\mathbf { W } _ { t } ^ { Q }$ , compute gradients $\nabla f ( \mathbf { W } _ { t } ^ { Q } ; \pmb { \xi } )$ , quantize them, and send quantized gradients back.   
3. The master dequantizes gradients, updates quantized optimizer states $( \mathrm { e . g . }$ , momentum, second moment), and applies the optimizer update. Updated states are re-quantized for storage.

The first two steps can be illustrated by Algorithm 1, while the third step depends on the choice of optimizer (e.g., Adam in Algorithm 2 or Muon in Algorithm 3). The dashed arrows in Figure 2 highlight the quantization operations applied to weights, gradients, and optimizer states within the proposed framework.

Relative errors. We denote the relative errors q of different components after applying Q as

$q _ { W } \quad ( \mathrm { w e i g h t s } ) , \qquad q _ { G } \quad ( \mathrm { g r a d i e n t s } ) , \qquad q _ { M } \quad ( \mathrm { f i r s t ~ m o m e n t } ) , \qquad q _ { V } \quad ( \mathrm { s e c o n d ~ m o m e n t } ) .$

![](images/478e69422e6852181157aad9d4f2f04e3bc1ad44aabb709dec806b04a7c1162a.jpg)  
Figure 2: An analytical low-precision training framework

# Algorithm 1 Analytical Adaptive Method Quantization Training Framework

1: Input 1: Algorithm $\mathcal { A } \in \{ \mathrm { A d a m }$ , Muon} and its parameters set $\Theta \in \{ \{ \beta _ { 1 } , \beta _ { 2 } , \epsilon \} , \{ \beta \} \}$ , initial weights $\mathbf { W } _ { 0 } ^ { \bar { ( ) } } ,$ learning rate schedule $\{ \eta _ { t } \}$ , batch size B, quantization operator Q   
2: for $\bar { t } = 0 , \ldots , T - 1$ do   
3: Sample batch $\{ \pmb { \xi } _ { t , i } \} _ { i = 1 } ^ { B }$ uniformly ▷ B workers   
$\begin{array} { r } { \mathbf { G } _ { t } = \frac { 1 } { B } \sum _ { i = 1 } ^ { B } \nabla ^ { Q } f ( \mathbf { W } _ { t } ^ { Q } ; \pmb { \xi } _ { t , i } ) } \end{array}$ ▷ Master receives B quantized gradients   
5: $\mathbf { W } _ { t + 1 } = \overline { { \mathcal { A } } } ( \mathbf { W } _ { t } , \mathbf { G } _ { t } , \mathbf { \Theta } _ { t } )$ ▷ Update by Adam or Muon   
6: end for

# Algorithm $\mathbf { 2 } \operatorname { A d a m } ( \mathbf { W } _ { t } , \mathbf { G } _ { t } , \mathbf { \Theta } _ { t } )$

1: $\{ \beta _ { 1 } , \beta _ { 2 } , \epsilon \}  \Theta$   
2: $\mathbf { M } _ { t }  \beta _ { 1 } \mathbf { M } _ { t - 1 } ^ { Q } + \mathbf { G } _ { t } \mathrm { i f } \ t > 0$ else ${ \bf { M } } _ { 0 } = { \bf { \Phi } }$ G0   
3: $\mathbf { V } _ { t }  \beta _ { 2 } \mathbf { V } _ { t - 1 } ^ { Q } + \mathbf { G } _ { t } ^ { 2 } \mathrm { i f } t > 0$ else ${ \bf V } _ { 0 } = { \bf G } _ { 0 } ^ { 2 }$   
4: return ${ \mathbf W } _ { t } - { \eta _ { t } } { \mathbf M _ { t } } / \sqrt { { \mathbf V } _ { t } + { \epsilon } { \mathbf 1 } }$

# Algorithm $3 \mathrm { M u o n } ( \mathbf { W } _ { t } , \mathbf { G } _ { t } , \mathbf { \Theta } _ { t } )$

1: $\{ \beta \}  \Theta$   
2: $\mathbf { M } _ { t } = \beta \mathbf { M } _ { t - 1 } ^ { Q } + ( 1 - \beta ) \mathbf { G } _ { t }$ if $t > 0$ else ${ \bf M } _ { 0 } = { \bf G } _ { 0 }$   
3: $( \mathbf { U } _ { t } , \mathbf { S } _ { t } , \mathbf { V } _ { t } ) = \mathrm { S V D } ( \mathbf { M } _ { t } )$   
4: return $\mathbf { W } _ { t } - \eta _ { t } \mathbf { U } _ { t } \mathbf { V } _ { t } ^ { \top }$

Each error term arises from applying a floating-point quantization operator Q that satisfies Assumption 3.1. Formally, for any quantized quantity Xt (e.g., Wt, Gt, Mt, Vt) at iteration t, its relative quantization error is defined as the smallest constant $q \geq 0$ such that

$$
| [ \mathbf {X} _ {t} ^ {Q} ] _ {i j} - [ \mathbf {X} _ {t} ] _ {i j} | \leq q _ {X} | [ \mathbf {X} _ {t} ] _ {i j} |, \quad \forall t \in 0, \dots , T - 1.
$$

In particular, we have

$$
q _ {W} := \inf  \left\{q \geq 0: | [ \mathbf {W} _ {t} ^ {Q} ] _ {i j} - [ \mathbf {W} _ {t} ] _ {i j} | \leq q | [ \mathbf {W} _ {t} ] _ {i j} |, \forall t \right\},
$$

$$
q _ {G} := \inf  \left\{q \geq 0: | [ \mathbf {G} _ {t} ^ {Q} ] _ {i j} - [ \mathbf {G} _ {t} ] _ {i j} | \leq q | [ \mathbf {G} _ {t} ] _ {i j} |, \forall t \right\},
$$

$$
q _ {M} := \inf  \left\{q \geq 0: | [ \mathbf {M} _ {t} ^ {Q} ] _ {i j} - [ \mathbf {M} _ {t} ] _ {i j} | \leq q | [ \mathbf {M} _ {t} ] _ {i j} |, \forall t \right\},
$$

$$
q _ {V} := \inf  \left\{q \geq 0: | [ \mathbf {V} _ {t} ^ {Q} ] _ {i j} - [ \mathbf {V} _ {t} ] _ {i j} | \leq q | [ \mathbf {V} _ {t} ] ] _ {i j} |, \forall t \right\}.
$$

This framework is more general than most prior theoretical analyses, which typically consider quantization of only a subset of components (e.g., gradients).

Optimizers. We focus on two adaptive optimizers: Adam (Kingma, 2014) and Muon (Jordan et al., 2024). Algorithm 1 outlines the general quantized training loop, while Algorithms 2 and 3 detail the specific update rules for Adam1 and Muon, respectively. Note that the quantization operator Q can represent any floating-point quantization (e.g., fp32 → bf16 or fp8) satisfying Assumption 3.1.

In the following sections, we will analyze the convergence of quantized Adam and Muon under this framework with relative quantization errors $\left( q _ { W } , q _ { G } , q _ { M } , q _ { V } \right)$ .

# 4 MAIN RESULTS

We now present our main theoretical results on the convergence of quantized Adam and Muon under the analytical framework in Section 3. We begin by stating the assumptions required for our analysis, followed by the convergence theorems for each optimizer.

Assumption 4.1 (Unbiased Stochastic Gradient). The stochastic gradient $\nabla f ( \mathbf { W } ; \pmb { \xi } )$ is an unbiased estimator of the true gradient $\nabla F ( \mathbf { W } ) , \mathrm { i . e . , } \mathbb { E } [ \nabla f ( \mathbf { W } ; \pmb { \xi } ) ] = \nabla \tilde { F ( } \mathbf { W } )$ .

Assumption 4.2 (Stochastic Gradient Bounds). The stochastic gradient $\nabla f ( \mathbf { W } ; \pmb { \xi } )$ satisfies the following bounds depending on the algorithm:

• Adam: The stochastic gradient is √ $\ell _ { \infty }$ uniformly almost surely bounded, i.e., there exists a constant $R > { \sqrt { \epsilon } }$ (where $\epsilon > 0$ is the stability constant used to simplify the final bounds) such that

$$
\| \nabla f (\mathbf {W}; \pmb {\xi}) \| _ {\infty} = \max  _ {i, j} | [ \nabla f (\mathbf {W}; \pmb {\xi}) ] _ {i j} | \leq R - \sqrt {\epsilon}, \quad \mathrm {a . s .}.
$$

• Muon: The stochastic gradient has bounded variance, i.e., there exists a constant $\sigma > 0$ such that

$$
\mathbb {E} [ \| \nabla f (\mathbf {W}; \pmb {\xi}) - \nabla F (\mathbf {W}) \| _ {F} ^ {2} ] \leq \sigma^ {2}.
$$

Assumption 4.3 (Smoothness). The objective function $F : \mathbb { R } ^ { m \times n }  \mathbb { R }$ is L-smooth, i.e., for any X, $\mathbf { Y } \in \mathbb { R } ^ { m \times n }$ , we have

$$
\| \nabla F (\mathbf {X}) - \nabla F (\mathbf {Y}) \| _ {F} \leq L \| \mathbf {X} - \mathbf {Y} \| _ {F}.
$$

Assumptions 4.1, 4.2 and 4.3 are standard in the analysis of smooth non-convex stochastic optimization (Zaheer et al., 2018; Chen et al., 2019; Zou et al., 2019; Defossez et al., 2022; Chen et al., 2022; ´ Zhang et al., 2022; Wang et al., 2023). They are usually employed to control the stochastic gradient noise and the local geometry of the objective function.

We remark that a more general $( L _ { 0 } , L _ { 1 } )$ -smoothness condition (Zhang et al., 2020), which has been adopted in recent analyses of Adam (Li et al., 2023; Wang et al., 2024; Hong & Lin, 2024), allows the smoothness constant to depend on the gradient norm: $\| \nabla F ( \mathbf { X } ) - \nabla F ( \mathbf { \bar { Y } } ) \| _ { F } \leq$ $( L _ { 0 } + L _ { 1 } \| \nabla F ( \mathbf { Y } ) \| _ { F } ) \| \mathbf { X } - \mathbf { Y } \| _ { F }$ . While this condition can better capture practical deep learning scenarios, since our focus is on characterizing how quantization errors influence the convergence behavior of Adam and Muon, we adopt the standard L-smoothness assumption for simplicity. Extending our results to $( L _ { 0 } , L _ { 1 } )$ -smoothness remains an interesting direction for future work.

Finally, we assume the optimization begins from a controlled initialization:

Assumption 4.4 (Bounded Initialization). The initial parameter matrix $\mathbf { W } _ { 0 }$ and its gradient are bounded in Frobenius norm, i.e., $\| \mathbf { W } _ { 0 } \| _ { F } \leq D , \ \| \nabla F ( \mathbf { \dot { W } } _ { 0 } ) \| _ { F } \leq G$ , for some constants $D , G > 0$ .

Bounding the initialization ensures that quantization errors remain controlled and their propagation through the optimization iterations can be rigorously analyzed, which is crucial for establishing convergence guarantees under low-precision training.

# 4.1 THEORETICAL RESULTS OF ADAM

We first present the convergence result of Adam under FP quantization in the following theorem.

Theorem 4.5 (Convergence of Quantized Adam). Suppose Assumptions 3.1, 4.1–4.4 hold. Let $d = m n$ be the number of trainable parameters, consider the Quantized Adam algorithm defined in 1 run for T iterations with $\eta _ { t } = ( 1 - \beta _ { 1 } ) \Omega _ { t } \eta$ , where $\begin{array} { r } { \Omega _ { t } = \sqrt { \sum _ { j = 0 } ^ { t - 1 } \beta _ { 2 } ^ { j } } } \end{array}$ . Suppose $\beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } <$ $\beta _ { 2 } ( 1 - q _ { V } ) , \beta _ { 1 } ( 1 + q _ { M } ) < \beta _ { 2 } ( 1 - q _ { V } )$ , and $2 \beta _ { 1 } / ( 1 - \beta _ { 1 } ) \le \dot { T }$ , then for an iteration index τ chosen randomly from $\{ 0 , \ldots , T - 1 \}$ with $P ( \tau = j ) \propto ( 1 - \beta _ { 1 } ^ { T - j } )$ , we have:

$$
\begin{array}{l} \mathbb {E} \left[ | | \nabla F (\mathbf {W} _ {\tau}) | | _ {F} ^ {2} \right] \leq 4 (1 + q _ {G}) R \frac {F _ {0} - F _ {*}}{\eta T} + \frac {\widetilde {Q} (T)}{T} + \frac {2 q _ {W} T \eta \cdot (1 - \beta_ {1}) d ^ {\frac {3}{2}} \eta L (1 + q _ {G}) R ^ {2}}{\sqrt {\epsilon} (1 - \beta_ {2}) \sqrt {1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \\ + \frac {4 (1 + q _ {G}) d}{\sqrt {\epsilon (1 - \beta_ {2})}} \left(q _ {G} R ^ {3} + L q _ {W} R ^ {2} D\right) + \frac {C}{T} \left(\ln \left(1 + \frac {\left((1 + q _ {G}) R\right) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right), \\ \end{array}
$$

![](images/09314f6b93d8d0db602dc2ee23bc5cf441a53769ed9d6f224ea3dc99a5fcf9a8.jpg)

![](images/c50d48d31d78217717a6848cb2e535ff84ab0188c4e02e8aedbdb032b0cc572d.jpg)  
Figure 3: Rosenbrock: Adam gradient norms under different mantissa precisions M (left: full 10,000 iterations; right: last 100 iterations). Larger mantissa bit-lengths yield smaller converged gradient norms. Together with Figure 5, this shows that higher precision reduces quantization error and improves convergence, consistent with Theorem 4.5.

where $C$ is a constant depending on the problem hyperparameters, and $\widetilde Q ( T )$ is a function with respect to $T , q _ { V } , q _ { G } ,$ , and $q _ { M }$ , which approaches zero when $q _ { V } , q _ { M } \to 0$ (please refer to Eq A.43 for their detailed formula).

Moreover, by setting $\eta = \Theta ( 1 / \sqrt { T } ) , 1 - \beta _ { 2 } = \Theta ( 1 / T ) , q _ { G } = \mathcal { O } ( 1 / T ) , q _ { M } = \mathcal { O } ( 1 / T ) , q _ { V } =$ $\mathcal { O } ( 1 / T ^ { 2 } ) , q _ { W } = \mathcal { O } ( 1 / T ^ { 2 } )$ , then $\tilde { Q } ( T ) / T = \mathcal { O } ( T ^ { - 1 / 2 } )$ (refer to Eq. A.44 for calculation details) and

$$
\mathbb {E} [ \| \nabla F (\mathbf {W} _ {\tau}) \| _ {F} ] = \widetilde {\mathcal {O}} \left(T ^ {- 1 / 4}\right).
$$

Theorem 4.5 provides the first convergence guarantee for Adam under a practical floating-point quantization model (Peng et al., 2023; Liu et al., 2024; Fishman et al., 2025), in contrast to prior works that assume unbiased quantization or error-feedback mechanisms (Jiang & Agrawal, 2018; Chen et al., 2021; Modoranu et al., 2024). The most similar prior theoretical work is Ozkara et al. (2025), whose analysis also builds on Defossez et al. (2022); however, they consider only quantiza- ´ tion of the final weight update, assuming full-precision gradients and optimizer states with $\beta _ { 1 } = 0 ,$ and thus do not capture the recursive error propagation arising from fully quantized Adam under realistic floating-point rounding. Our analysis demonstrates that by setting the hyperparame-√ ters as $\eta = \Theta ( 1 / \sqrt { T } )$ and $1 - \beta _ { 2 } = \Theta ( 1 / T )$ , and ensuring the relative quantization errors satisfy $q _ { G } , q _ { M } = \mathcal { O } ( 1 / T )$ and $q _ { W } , q _ { V } = \dot { \mathcal { O } } ( 1 / T ^ { 2 } )$ , Quantized Adam achieves a convergence rate of $\widetilde { \mathcal { O } } ( T ^ { - 1 / 4 } )$ , which successfully matches the established one for its full-precision counterpart in smooth non-convex optimization (Guo et al., 2021; Defossez et al., 2022; Wang et al., 2023; Hong ´ & Lin, 2024).

Our theorem further reveals a nuanced sensitivity to different types of quantization error. The required precision for the second moment $( q _ { V } )$ is stricter than for the first moment $\left( q _ { M } \right)$ . This sensitivity arises because accumulated errors in the second-moment estimate $\mathbf { V } _ { t }$ are non-linearly amplified by the update step’s inverse square root. This theoretical finding provides a rigorous explanation for the empirical observation that the second moment often require higher precision than the first moment in low-bit training setups (Peng et al., 2023; Yu et al., 2024; Fishman et al., 2025). Similarly, the stricter precision requirement for weights $( q _ { W } = \mathcal { O } ( 1 / T ^ { 2 } ) )$ is necessary to control error accumulation over the entire training trajectory. Our analysis must account for the potential growth of weight magnitudes throughout training, which acts as an amplification factor for the relative quantization error. To guarantee convergence under this worst-case scenario of unbounded weight growth, the proof requires $q _ { W }$ to decay rapidly to counteract this amplification. However, this strict condition is a consequence of the proof’s generality. In practice, where weight norms often remain bounded, this error amplification is less severe, and the precision requirement for $q _ { W }$ could be relaxed to $\mathcal { O } ( 1 / T )$ ).

![](images/cdb9288085da926d13dc8635d0189f5b1a1e6059466f71ff80a379929919ac1a.jpg)

![](images/6a9ee20d4af91fd1d8ce74422a437e3416fab1ac62ca3d0a15821ca3aece088a.jpg)  
Figure 4: Rosenbrock: Muon gradient norms under different mantissa precisions M (left: full 10,000 iterations; right: last 100 iterations). Larger mantissa bit-lengths yield smaller converged gradient norms. Together with Figure 6, this shows that higher precision reduces quantization error and improves convergence, consistent with Theorem 4.6.

# 4.2 THEORETICAL RESULTS OF MUON

Then, we present the convergence result of quantized Muon in the following theorem.

Theorem 4.6 (Convergence of Quantized Muon). Suppose Assumptions 3.1, 4.1–4.4 hold. Consider the Quantized Muon algorithm in 1 and 3 run for T iterations with $\eta _ { t } = \eta , \beta ( 1 + q _ { M } ) < 1$ , then

$$
\begin{array}{l} \frac {1}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) \| _ {F} ] \leq \frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{\eta T} + \frac {2 \beta L \eta r}{1 - \beta} + \frac {6 \sigma \sqrt {r}}{T (1 - \beta) \sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {6 \sigma \sqrt {r}}{\sqrt {B}} + \\ \frac {L \eta r}{2} + C _ {2} \cdot \left(q _ {G} + q _ {W} + q _ {G} T \eta + q _ {W} T \eta + \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} (1 + T \eta)\right), \\ \end{array}
$$

where $C _ { 2 }$ is absolute constant, $r = \operatorname* { m i n } \{ m , n \}$ . Moreover, suppose $F ( \mathbf { W } _ { 0 } ) - F ^ { * } \leq \Delta$ for constant $\Delta > 0$ , set $1 - \beta = \Theta ( T ^ { - 1 / 2 } ) , \eta = \Theta ( T ^ { - 3 / 4 } )$ , and B = 1, if $q _ { G } = q _ { W } = q _ { M } = \mathcal { O } ( T ^ { - 1 / 2 } )$ , then

$$
\frac {1}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) \| _ {F} ] = \mathcal {O} (T ^ {- 1 / 4}).
$$

Theorem 4.6 establishes the convergence of Quantized Muon under relative quantization errors $\left( q _ { W } , q _ { G } , q _ { M } \right)$ for weights, gradients, and momentum, respectively—a practical setting for lowprecision training (Peng et al., 2023; Liu et al., 2024; Fishman et al., 2025), in contrast to prior works that assume unbiased quantization or error-feedback mechanisms (Jiang & Agrawal, 2018; Chen et al., 2021; Modoranu et al., 2024). As a sanity check, when $q _ { W } = q _ { G } = q _ { M } = 0 ,$ , our result recovers the exact convergence rate $\mathcal { O } ( 1 / T ^ { 1 / 4 } )$ of Shen et al. (2025) up to constant factors. More importantly, as long as the mantissa length of the floating-point format scales logarithmically with T , i.e., M = Ω(log T ), the quantization errors decay as $q _ { W } = q _ { G } = q _ { M } = \mathcal { O } ( T ^ { - 1 / 2 } )$ . With appropriate choices of η and $\beta$ (as in Theorem 4.6), the full-precision convergence rate $\mathcal { O } ( T ^ { - 1 / 4 } )$ is preserved.

Finally, we highlight a sharp contrast with quantized Adam. Theorem 4.6 requires only relative errors on the order of $q = \mathcal { O } ( T ^ { - 1 / 2 } )$ , whereas Theorem 4.5 demands stricter conditions, at least $q = \mathcal { O } ( T ^ { - 1 } )$ ) and in some cases $q = \mathcal { O } ( T ^ { - 2 } )$ . This theoretical distinction explains why Muon adapts more efficiently to low-precision settings than Adam, corroborating the empirical observations of Liu et al. (2025).

Experiments. We evaluate our theory on synthetic, image, and LLM benchmarks.

Synthetic setup. For the synthetic benchmark, we adopt the classical Rosenbrock function (Rosenbrock, 1960). Let $\mathbf { W } \in \mathbb { R } ^ { m \times n }$ , and define $\begin{array} { r } { \mathbf { { \cal F } ( \mathbf { W } ) } = \sum _ { j = 1 } ^ { n - 1 } \left( 1 0 0 \| \mathbf { W } _ { j + 1 } - \mathbf { W } _ { j } ^ { 2 } \| _ { F } ^ { 2 } + \| \mathbf { 1 } _ { m } - \mathbf { W } _ { j } \| _ { F } ^ { 2 } \right) } \end{array}$ , where $\mathbf { W } _ { j }$ denotes the j-th column of W and ${ \bf 1 } _ { m }$ is the m-dimensional all-ones vector. We set $m = 5 0 , n = 1 0 0$ , and run $T = 1 0 \AA , 0 0 0$ iterations with learning rate $\eta = 5 \times 1 0 ^ { - 4 }$ . Mantissa

bit-lengths are selected from $M = 4 , 8 , 1 6 , 2 4 , 3 2 , 5 2$ to quantize gradients, weights, and optimizer states. For Adam, we use $\beta _ { 1 } = 0 . 9 , \beta _ { 2 } = 0 . 9 9 9$ , and $\epsilon = 1 0 ^ { - 8 } ;$ for Muon, we set $\beta = 0 . 9$ and employ $n _ { s } = 1 0$ power iterations, following Jordan et al. (2024).

CIFAR-10 setup. We train a 4-layer fully connected network $\mathrm { [ F C ( 5 1 2 ) - R e L U - F C ( 2 5 6 ) - }$ $\mathrm { R e L U - F C ( 6 4 \bar { ) } - R e L U - F C ( 1 \bar { 0 } ) } ]$ ] on CIFAR-10 using Adam and Muon. Additional implementation details are provided in Appendix C.

nanoGPT setup. We train nanoGPT on OpenWebText (∼ 26M parameters, 4 layers, 4 heads, embedding 384, batch size 128, block size 512). Both AdamW and Muon are tested under varying mantissa lengths M, with Muon applied to 2D parameters in transformer blocks and AdamW applied to all 1D parameters (embedding, lm head, layernorm).

Empirical Validation of Theory. Across all benchmarks, our results empirically validate Theorems 4.5 and 4.6. We observe a direct link between quantization error and convergence. As shown across the Rosenbrock, CIFAR-10, and nanoGPT experiments (Figures 3, 4, 8, 9, 12, 13), very low mantissa lengths (M) lead to significant convergence degradation. This degradation correlates directly with high relative quantization errors (detailed in Appendix Figures 5, 6, 10, 11), which stall the optimization. Conversely, moderate M values yield sufficiently small errors, enabling convergence nearly identical to the full-precision baseline. Furthermore, our experiment in Figure 7 explicitly confirms our analysis of Adam, showing that optimizer sensitivity to quantization error increases significantly as $\beta _ { 2 }  1$ . The language modeling results in Figure 13 suggest that Muon is more robust than AdamW under low-precision training, consistent with Theorems 4.5 and 4.6. We provide full experimental details and results in Appendix C.

# 5 CONCLUSION AND LIMITATIONS

We introduced the first theoretical framework for analyzing adaptive optimizers under realistic floating-point quantization, jointly modeling the quantization of gradients, parameters, and optimizer states. Unlike prior work, our analysis does not rely on unbiased quantization or error feedback—assumptions that are impractical in modern large-scale low-precision training. Within this framework, we derived the first convergence guarantees for Adam and Muon, with rates expressed explicitly in terms of component-wise quantization errors. Our results highlight that Adam is highly sensitive to parameter and second-moment quantization due to its reliance on $\beta _ { 2 } \  \ 1$ , whereas Muon requires weaker error control and is therefore more robust. These findings explain empirical observations in large-scale LLM training and narrow the gap between practice and theory.

Limitations and Future Directions. Several challenges remain. First, our analysis focuses on smooth unconstrained non-convex objectives, leaving open extensions to broader settings, including $( L _ { 0 } , L _ { 1 } )$ )-smooth functions (Zhang et al., 2020), non-smooth convex objectives (Mishchenko & Defazio, 2023; Defazio et al., 2024), constrained or composite problems (Kovalev, 2025; Pethick et al., 2025), and structured scenarios studied in recent works (Shen et al., 2025). Second, our theoretical guarantees assume an increasing-bit regime, $M = \Omega ( \log T )$ , to control cumulative quantization error. In practice, bit-width is typically fixed (e.g., FP8 or BF16), which means convergence is guaranteed only to a neighborhood of a stationary point; understanding why moderate fixed precision suffices empirically remains an open question. Third, we focus primarily on fully quantized Adam/Muon and have not yet extended the framework to other popular optimizers benchmarked in LLM training (Vlassis et al., 2025; Semenov et al., 2025; Wen et al., 2025). Finally, our analysis models quantized states under exact arithmetic and does not account for practical considerations such as low-precision operations (e.g., FP8 matrix multiplications) or communication-efficient distributed training, which are critical for large-scale training. Incorporating these aspects would provide a more complete theoretical account of large-scale low-precision optimization.

# ACKNOWLEDGMENTS

We would like to thank the anonymous reviewers and area chairs for their helpful comments. We acknowledge the support from NSFC 62306252, Hong Kong ECS award 27309624, Guangdong NSF 2024A1515012444, and the central fund from HKU IDS.

# ETHICS STATEMENT

We have carefully reviewed the ICLR Code of Ethics and affirm that our work does not raise any significant ethical concerns. Our research is purely theoretical and experimental within the scope of optimization and quantization. It does not involve human subjects, personally identifiable or sensitive data, or applications that may pose harm. All experiments are conducted on synthetically generated datasets and standard benchmark datasets (e.g., CIFAR-10) and are intended solely to validate the theoretical analysis. We believe our methodology and contributions adhere to principles of fairness, transparency, and research integrity.

# REPRODUCIBILITY STATEMENT

We have made significant efforts to ensure the reproducibility of our work. All theoretical results are fully detailed, with complete proofs provided in Appendix A and Appendix B. The experimental setup, including training protocols, hyperparameters, and evaluation details, is comprehensively documented in Appendix C. Experiments are conducted on both synthetically generated datasets and the CIFAR-10 benchmark dataset; for synthetic datasets, precise generation procedures are included to eliminate ambiguity. Together, these details allow independent researchers to reproduce both the theoretical and experimental results that support the main conclusions of the paper.

# REFERENCES

Dan Alistarh, Demjan Grubic, Jerry Li, Ryota Tomioka, and Milan Vojnovic. Qsgd: Communication-efficient sgd via gradient quantization and encoding. Advances in neural information processing systems, 30, 2017. URL https://proceedings.neurips.cc/paper_files/paper/2017/file/ 6c340f25839e6acdc73414517203f5f0-Paper.pdf.   
Matias D Cattaneo, Jason Matthew Klusowski, and Boris Shigida. On the implicit bias of adam. In International Conference on Machine Learning, pp. 5862–5906. PMLR, 2024.   
Congliang Chen, Li Shen, Haozhi Huang, and Wei Liu. Quantized adam with error feedback. ACM Transactions on Intelligent Systems and Technology (TIST), 12(5):1–26, 2021.   
Congliang Chen, Li Shen, Fangyu Zou, and Wei Liu. Towards practical adam: Non-convexity, convergence theory, and mini-batch acceleration. Journal of Machine Learning Research, 23 (229):1–47, 2022.   
Xiangyi Chen, Sijia Liu, Ruoyu Sun, and Mingyi Hong. On the convergence of a class of Adam-type algorithms for non-convex optimization. arXiv preprint arXiv:1808.02941, 2018.   
Xiangyi Chen, Sijia Liu, Ruoyu Sun, and Mingyi Hong. On the convergence of a class of adam-type algorithms for non-convex optimization. In International Conference on Learning Representations, 2019. URL https://openreview.net/forum?id=H1x-x309tm.   
Soham De, Anirbit Mukherjee, and Enayat Ullah. Convergence guarantees for RMSProp and Adam in non-convex optimization and an empirical comparison to Nesterov acceleration. arXiv preprint arXiv:1807.06766, 2018.   
Aaron Defazio, Xingyu Alice Yang, Ahmed Khaled, Konstantin Mishchenko, Harsh Mehta, and Ashok Cutkosky. The road less scheduled. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024. URL https://openreview.net/forum?id= 0XeNkkENuI.   
Alexandre Defossez, Leon Bottou, Francis Bach, and Nicolas Usunier. A simple convergence proof ´ of adam and adagrad. Transactions on Machine Learning Research, 2022. ISSN 2835-8856. URL https://openreview.net/forum?id=ZPQhzTSWA7.   
Tim Dettmers, Mike Lewis, Sam Shleifer, and Luke Zettlemoyer. 8-bit optimizers via block-wise quantization. arXiv preprint arXiv:2110.02861, 2021.

John Duchi, Elad Hazan, and Yoram Singer. Adaptive subgradient methods for online learning and stochastic pptimization. Journal of Machine Learning Research, 12(7), 2011.   
Matthew Faw, Isidoros Tziotis, Constantine Caramanis, Aryan Mokhtari, Sanjay Shakkottai, and Rachel Ward. The power of adaptivity in sgd: Self-tuning step sizes with unbounded gradients and affine variance. In Po-Ling Loh and Maxim Raginsky (eds.), Proceedings of Thirty Fifth Conference on Learning Theory, Proceedings of Machine Learning Research. PMLR, 2022.   
Maxim Fishman, Brian Chmiel, Ron Banner, and Daniel Soudry. Scaling FP8 training to trilliontoken LLMs. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=E1EHO0imOb.   
Aaron Gokaslan, Vanya Cohen, Ellie Pavlick, and Stefanie Tellex. Openwebtext corpus. http: //Skylion007.github.io/OpenWebTextCorpus, 2019.   
Zhishuai Guo, Yi Xu, Wotao Yin, Rong Jin, and Tianbao Yang. A novel convergence analysis for algorithms of the Adam family and beyond. arXiv preprint arXiv:2104.14840, 2021.   
G Hinton, N Srivastava, and K Swersky. Lecture 6d-a separate, adaptive learning rate for each connection. Slides of Lecture Neural Networks for Machine Learning, 1:1–31, 2012.   
Yusu Hong and Junhong Lin. High probability convergence of Adam under unbounded gradients and affine variance noise. arXiv preprint arXiv:2311.02000, 2023.   
Yusu Hong and Junhong Lin. On convergence of adam for stochastic optimization under relaxed assumptions. Advances in Neural Information Processing Systems, 37:10827–10877, 2024.   
Lu Hou, Ruiliang Zhang, and James T Kwok. Analysis of quantized models. In International Conference on Learning Representations, 2019.   
IEEE. Ieee standard for floating-point arithmetic. IEEE Std 754-2019 (Revision of IEEE 754-2008), pp. 1–84, 2019. doi: 10.1109/IEEESTD.2019.8766229.   
Peng Jiang and Gagan Agrawal. A linear speedup analysis of distributed deep learning with sparse and quantized communication. In S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi, and R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 31. Curran Associates, Inc., 2018. URL https://proceedings.neurips.cc/paper_ files/paper/2018/file/17326d10d511828f6b34fa6d751739e2-Paper.pdf.   
Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024. URL https: //kellerjordan.github.io/posts/muon/.   
Dhiraj Kalamkar, Dheevatsa Mudigere, Naveen Mellempudi, Dipankar Das, Kunal Banerjee, Sasikanth Avancha, Dharma Teja Vooturi, Nataraj Jammalamadaka, Jianyu Huang, Hector Yuen, et al. A study of bfloat16 for deep learning training. arXiv preprint arXiv:1905.12322, 2019.   
Sai Praneeth Karimireddy, Quentin Rebjock, Sebastian Stich, and Martin Jaggi. Error feedback fixes signsgd and other gradient compression schemes. In International conference on machine learning, pp. 3252–3261. PMLR, 2019.   
Diederik P Kingma. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.   
Anastasia Koloskova, Tao Lin, Sebastian U Stich, and Martin Jaggi. Decentralized deep learning with arbitrary communication compression. In International Conference on Learning Representations, 2020. URL https://openreview.net/forum?id=SkgGCkrKvH.   
Dmitry Kovalev. Understanding gradient orthogonalization for deep learning via non-euclidean trust-region optimization. arXiv preprint arXiv:2503.12645, 2025.   
Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. 2009.

Andrey Kuzmin, Mart Van Baalen, Yuwei Ren, Markus Nagel, Jorn Peters, and Tijmen Blankevoort. Fp8 quantization: The power of the exponent. Advances in Neural Information Processing Systems, 35:14651–14662, 2022.   
Bingrui Li, Jianfei Chen, and Jun Zhu. Memory efficient optimizers with 4-bit states. Advances in Neural Information Processing Systems, 36, 2024.   
Haochuan Li, Alexander Rakhlin, and Ali Jadbabaie. Convergence of adam under relaxed assumptions. Advances in Neural Information Processing Systems, 36:52166–52196, 2023.   
Huan Li, Yiming Dong, and Zhouchen Lin. On the $O ( { \sqrt { d } } / T ^ { 1 / 4 } )$ convergence rate of RMSProp and its momentum extension measured by l1 norm. Journal of Machine Learning Research, 26(131): 1–25, 2025. URL http://jmlr.org/papers/v26/24-0523.html.   
Xiaoyu Li and Francesco Orabona. On the convergence of stochastic gradient descent with adaptive stepsizes. In AI Stats, 2019.   
Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024.   
Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, et al. Muon is scalable for llm training. arXiv preprint arXiv:2502.16982, 2025.   
Shih-yang Liu, Zechun Liu, Xijie Huang, Pingcheng Dong, and Kwang-Ting Cheng. Llm-fp4: 4-bit floating-point quantized transformers. arXiv preprint arXiv:2310.16836, 2023.   
Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019. URL https://openreview.net/forum?id= Bkg6RiCqY7.   
Ilia Markov, Adrian Vladu, Qi Guo, and Dan Alistarh. Quantized distributed training of large models with convergence guarantees. In International Conference on Machine Learning, pp. 24020– 24044. PMLR, 2023.   
Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, et al. Mixed precision training. arXiv preprint arXiv:1710.03740, 2017.   
Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, et al. Fp8 formats for deep learning. arXiv preprint arXiv:2209.05433, 2022.   
Konstantin Mishchenko and Aaron Defazio. Prodigy: An expeditiously adaptive parameter-free learner. arXiv preprint arXiv:2306.06101, 2023.   
Ionut-Vlad Modoranu, Mher Safaryan, Grigory Malinovsky, Eldar Kurtic, Thomas Robert, Peter ´ Richtarik, and Dan Alistarh. Microadam: Accurate adaptive optimization with low space over-´ head and provable convergence. Advances in Neural Information Processing Systems, 37:1–43, 2024.   
NVIDIA. Nvidia h100 tensor core gpu architecture, 2022. URL https://resources. nvidia.com/en-us-tensor-core.   
Kaan Ozkara, Tao Yu, and Youngsuk Park. Stochastic rounding for LLM training: Theory and practice. In The 28th International Conference on Artificial Intelligence and Statistics, 2025. URL https://openreview.net/forum?id=3j3NtXcc95.   
Houwen Peng, Kan Wu, Yixuan Wei, Guoshuai Zhao, Yuxiang Yang, Ze Liu, Yifan Xiong, Ziyue Yang, Bolin Ni, Jingcheng Hu, et al. Fp8-lm: Training fp8 large language models. arXiv preprint arXiv:2310.18313, 2023.

Thomas Pethick, Wanyun Xie, Kimon Antonakopoulos, Zhenyu Zhu, Antonio Silveti-Falls, and Volkan Cevher. Training deep learning models with norm-constrained LMOs. In Forty-second International Conference on Machine Learning, 2025. URL https://openreview.net/ forum?id=2Oqm2IzTy9.   
Sashank J Reddi, Satyen Kale, and Sanjiv Kumar. On the convergence of Adam and beyond. In Proc. of the International Conference on Learning Representations (ICLR), 2018.   
Thomas Robert, Mher Safaryan, Ionut-Vlad Modoranu, and Dan Alistarh. Ldadam: Adaptive optimization from low-dimensional gradient statistics. arXiv preprint arXiv:2410.16103, 2025.   
HoHo Rosenbrock. An automatic method for finding the greatest or least value of a function. The computer journal, 3(3):175–184, 1960.   
Naoki Sato, Hiroki Naganuma, and Hideaki Iiduka. Convergence bound and critical batch size of muon optimizer, 2025. URL https://arxiv.org/abs/2507.01598.   
Andrei Semenov, Matteo Pagliardini, and Martin Jaggi. Benchmarking optimizers for large language model pretraining. arXiv preprint arXiv:2509.01440, 2025.   
Wei Shen, Ruichuan Huang, Minhui Huang, Cong Shen, and Jiawei Zhang. On the convergence analysis of muon. arXiv preprint arXiv:2505.23737, 2025.   
Naichen Shi, Dawei Li, Mingyi Hong, and Ruoyu Sun. RMSProp converges with proper hyperparameter. In International Conference on Learning Representations, 2020.   
Hanlin Tang, Xiangru Lian, Shuang Qiu, Lei Yuan, Ce Zhang, Tong Zhang, and Ji Liu. Deepsqueeze: Decentralization meets error-compensated compression. arXiv preprint arXiv:1907.07346, 2019.   
Georgios Vlassis, Saleh Ashkboos, Alexandra Volkova, Torsten Hoefler, and Dan Alistarh. Beyond outliers: A study of optimizers under quantization. arXiv preprint arXiv:2509.23500, 2025.   
Bohan Wang, Yushun Zhang, Huishuai Zhang, Qi Meng, Zhi-Ming Ma, Tie-Yan Liu, and Wei Chen. Provable adaptivity in Adam. arXiv preprint arXiv:2208.09900, 2022.   
Bohan Wang, Jingwen Fu, Huishuai Zhang, Nanning Zheng, and Wei Chen. Closing the gap between the upper bound and lower bound of adam’s iteration complexity. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum? id=yDvb3mlogA.   
Bohan Wang, Yushun Zhang, Huishuai Zhang, Qi Meng, Ruoyu Sun, Zhi-Ming Ma, Tie-Yan Liu, Zhi-Quan Luo, and Wei Chen. Provable adaptivity of adam under non-uniform smoothness. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp. 2960–2969, 2024.   
Naigang Wang, Jungwook Choi, Daniel Brand, Chia-Yu Chen, and Kailash Gopalakrishnan. Training deep neural networks with 8-bit floating point numbers. Advances in neural information processing systems, 31, 2018.   
Ruizhe Wang, Yeyun Gong, Xiao Liu, Guoshuai Zhao, Ziyue Yang, Baining Guo, Zhengjun Zha, and Peng Cheng. Optimizing large language model training using fp4 quantization. In Fortysecond International Conference on Machine Learning, 2025.   
Shibo Wang and Pankaj Kanwar. Bfloat16: The secret to high performance on cloud tpus. Google Cloud Blog, 2019. URL https: //cloud.google.com/blog/products/ai-machine-learning/ bfloat16-the-secret-to-high-performance-on-cloud-tpus. Accessed: 2025-09-21.   
Kaiyue Wen, David Hall, Tengyu Ma, and Percy Liang. Fantastic pretraining optimizers and where to find them. arXiv preprint arXiv:2509.02046, 2025.   
Wei Wen, Cong Xu, Feng Yan, Chunpeng Wu, Yandan Wang, Yiran Chen, and Hai Li. Terngrad: Ternary gradients to reduce communication in distributed deep learning. Advances in neural information processing systems, 30, 2017.

Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari Morcos, Ali Farhadi, and Ludwig Schmidt. Stable and low-precision training for large-scale vision-language models. Advances in Neural Information Processing Systems, 36:10271–10298, 2023.   
Haocheng Xi, Yuxiang Chen, Kang Zhao, Kaijun Zheng, Jianfei Chen, and Jun Zhu. Jetfire: Efficient and accurate transformer pretraining with int8 data flow and per-block quantization. arXiv preprint arXiv:2403.12422, 2024.   
Haocheng Xi, Han Cai, Ligeng Zhu, Yao Lu, Kurt Keutzer, Jianfei Chen, and Song Han. COAT: Compressing optimizer states and activations for memory-efficient FP8 training. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview. net/forum?id=XfKSDgqIRj.   
Tao Yu, Gaurav Gupta, Karthick Gopalswamy, Amith R Mamidala, Hao Zhou, Jeffrey Huynh, Youngsuk Park, Ron Diamant, Anoop Deoras, and Luke Huan. Collage: Light-weight lowprecision strategy for LLM training. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pp. 57459–57479. PMLR, 21–27 Jul 2024. URL https:// proceedings.mlr.press/v235/yu24d.html.   
Manzil Zaheer, Sashank Reddi, Devendra Sachan, Satyen Kale, and Sanjiv Kumar. Adaptive methods for nonconvex optimization. Advances in Neural Information Processing Systems, 31, 2018.   
Chenyang Zhang, Difan Zou, and Yuan Cao. The implicit bias of adam on separable data. Advances in Neural Information Processing Systems, 37:23988–24021, 2024.   
Jingzhao Zhang, Tianxing He, Suvrit Sra, and Ali Jadbabaie. Why gradient clipping accelerates training: A theoretical justification for adaptivity. In International Conference on Learning Representations, 2020. URL https://openreview.net/forum?id=BJgnXpVYwS.   
Qi Zhang, Yi Zhou, and Shaofeng Zou. Convergence guarantees for rmsprop and adam in generalized-smooth non-convex optimization with affine noise variance, 2025. URL https: //arxiv.org/abs/2404.01436.   
Yushun Zhang, Congliang Chen, Naichen Shi, Ruoyu Sun, and Zhi-Quan Luo. Adam can converge without any modification on update rules. Advances in Neural Information Processing Systems, 35:28386–28399, 2022.   
Shuai Zheng, Ziyue Huang, and James Kwok. Communication-efficient distributed blockwise momentum sgd with error-feedback. Advances in Neural Information Processing Systems, 32, 2019.   
Jiecheng Zhou, Ding Tang, Rong Fu, Boni Hu, Haoran Xu, Yi Wang, Zhilin Pei, Zhongling Su, Liang Liu, Xingcheng Zhang, and Weiming Zhang. Towards efficient pre-training: Exploring fp4 precision in large language models. arXiv preprint arXiv:2502.11458, 2025.   
Difan Zou, Yuan Cao, Yuanzhi Li, and Quanquan Gu. Understanding the generalization of adam in learning neural networks with proper regularization. In The Eleventh International Conference on Learning Representations, 2023. URL https://openreview.net/forum?id= iUYpN14qjTF.   
Fangyu Zou, Li Shen, Zequn Jie, Weizhong Zhang, and Wei Liu. A sufficient condition for convergences of Adam and RMSProp. In Proceedings of the IEEE/CVF Conference on computer vision and pattern recognition, pp. 11127–11135, 2019.

# USE OF LARGE LANGUAGE MODELS

Polishing writing. We used multiple large language models (LLMs) to polish the presentation of the paper, focusing on grammar, fluency, and readability while preserving the technical meaning of the content. For each passage, we generated outputs from several LLMs and selected the best version based on clarity and accuracy. The LLMs served only as editorial assistants, and all suggested outputs were carefully checked and revised by the authors. The prompt used for polishing is as follows:

I am preparing a paper for ICLR in Optimization.

Please help me polish the following

[sentence/paragraph/section] to make it more logical, precise, clear, and accurate, while preserving the technical meaning and mathematical correctness. Focus on improving sentence structure, clarity, flow, and readability, and enhance logical coherence between statements. Highlight any ambiguities or imprecise statements and suggest more rigorous alternatives.

[sentence/paragraph/section]

Assisting LATEX code. We also used github copilot/cursor as a typing assistant to conveniently type LATEX code for mathematical formulas and derivations. All generated code was manually checked, corrected, and integrated by the authors.

# A PROOF OF THEOREM 4.5

# A.1 PRELIMINARIES

We consider an optimization problem in a d-dimensional space (let d = mn be the number of trainable parameters), where coordinates are indexed by $i \in [ d ] \stackrel { - } { = } \{ 1 , 2 , \ldots , d \}$ . Our algorithm generates a sequence of vectors $( \mathbf { u } _ { t } ) _ { t \in \mathbb { N } }$ , with the i-th component of ut denoted by $u _ { t , i }$ . The objective is to find a critical point of a global function $F : \mathbb { R } ^ { d } $ R within a stochastic framework, where we have access to a sequence of i.i.d. sample functions $( f _ { t } ) _ { t \in \mathbb { N } ^ { * } } \left( \mathbf { e . g } \right.$ ., the loss on a data minibatch). For any differentiable function $h : \mathbb { R } ^ { d }  \bar { \mathbb { R } } .$ , we denote its gradient by ∇h and its i-th component by $\nabla _ { i } h$ . Finally, we use a small constant $\epsilon > 0$ for numerical stability and let $\mathbb { E } _ { t } [ \cdot ]$ denote the conditional expectation given the history of samples $f _ { 1 } , \ldots , f _ { t - 1 }$ . We use $\mathrm { v e c } ( \cdot )$ to vectorize a matrix and mat(·) for the inverse operation.

Recall the dynamic system of our theoretical Quantized Adam. In the proof, we denote $\begin{array} { r l } { \mathbf { w } _ { t } } & { { } = } \end{array}$ vec $( \mathbf { W } _ { t } ) , \widehat { \mathbf { g } _ { t } } = \mathrm { v e c } ( \dot { \mathbf { G } } _ { t } )$ and the dimension $d = m \cdot n$ . For an iteration $t \in \mathbb { N } ^ { * }$ , we define:

$$
\left\{ \begin{array}{l l} m _ {t, i} & = \beta_ {1} m _ {t - 1, i} ^ {Q} + \widehat {g} _ {t, i} = \beta_ {1} (m _ {t - 1, i} + \xi_ {t - 1, i}) + (\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}), \\ v _ {t, i} & = \beta_ {2} v _ {t - 1, i} ^ {Q} + \widehat {g} _ {t, i} ^ {2} = \beta_ {2} (v _ {t - 1, i} + \theta_ {t - 1, i}) + (\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}) ^ {2}, \\ w _ {t, i} & = w _ {t - 1, i} - \eta_ {t} \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}}. \end{array} \right. \tag {A.1}
$$

with the step size given by

$$
\eta_ {t} = \eta (1 - \beta_ {1}) \sqrt {\frac {1 - \beta_ {2} ^ {t}}{1 - \beta_ {2}}}. \tag {A.2}
$$

Here, $\delta _ { t , i } , \ \xi _ { t - 1 , i } .$ , and $\theta _ { t - 1 , i }$ represent the quantization errors for the gradient, first moment, and second moment, respectively. Especially, $\begin{array} { r } { \nabla _ { i } f _ { t } \big ( { \mathbf { w } } _ { t - 1 } \big ) \ = \ \frac { 1 } { B } \sum _ { j = 1 } ^ { B } \nabla _ { i } f \big ( { \mathbf { w } } _ { t - 1 } ; \gamma _ { t , j } \big ) } \end{array}$ $\begin{array} { r } { \delta _ { t , i } = \frac { 1 } { B } \sum _ { j = 1 } ^ { B } \nabla _ { i } ^ { Q } f ( \mathbf { w } _ { t - 1 } ^ { Q } ; \gamma _ { t , j } ) - \frac { 1 } { B } \sum _ { j = 1 } ^ { B } \nabla _ { i } f _ { t } ( \mathbf { w } _ { t - 1 } ; \gamma _ { t , j } ) } \end{array}$ . And we have $\begin{array} { r l } { \mathbb { E } \left[ \nabla _ { i } f _ { t } ( \mathbf { w } _ { t - 1 } ) \right] = } & { { } } \end{array}$ $\nabla _ { i } F ( \mathbf { w } _ { t - 1 } )$ 1

Our convergence analysis for Quantized Adam is predicated on a specific, analytically convenient formulation of the algorithm. This section serves to rigorously justify our theoretical framework

by establishing two foundational equivalences. First, we demonstrate that our representation of the Adam update is equivalent to the standard formulation. Following the methodology of Defossez ´ et al. (2022), we absorb the scaling factor into the learning rate, which simplifies the recursive structure of the momentum term. Second, and more critically for our work, we prove that the theoretical analysis of quantizing these weighted-sum states is directly applicable to the practical scenario of quantizing the standard weighted-average states.

Equivalence with Standard Adam Our formulation in (A.1) utilizes a weighted sum for the moments, which differs slightly from the standard weighted-average approach in the original Adam algorithm (Kingma, 2014). The standard first moment, often expressed as $\widetilde { m } _ { t , i } ~ = ~ ( 1 ~ -$ $\textstyle \beta _ { 1 } ) \sum _ { k = 1 } ^ { t } \beta _ { 1 } ^ { t - k } { \widehat { g } } _ { k , i }$ , is simply a scaled version of our definition, i.e., $\widetilde { m } _ { t , i } = ( 1 - \beta _ { 1 } ) m _ { t , i }$ . This bconstant scaling factor can be directly absorbed into the learning rate.

Furthermore, the standard Adam algorithm includes bias correction terms to counteract the zeroinitialization of moments. These corrections are equivalent to using a time-dependent step size of the form:

$$
\eta_ {t, \mathrm {A d a m}} = \eta \cdot \frac {1 - \beta_ {1}}{\sqrt {1 - \beta_ {2}}} \cdot \frac {\sqrt {1 - \beta_ {2} ^ {t}}}{1 - \beta_ {1} ^ {t}}. \tag {A.3}
$$

For analytical tractability, our analysis adopts the simplified step size $\eta _ { t }$ from $( \mathsf { A } . 2 )$ , which omits the bias correction for the first moment $( m _ { t , i } )$ . This simplification is motivated by several practical and theoretical considerations. First, it ensures that our step size $\eta _ { t }$ is monotonic with respect to $t ,$ which is advantageous for the convergence proof. Second, for typical hyperparameter values (e.g., $\beta _ { 1 } = 0 . 9 , \beta _ { 2 } = \bar { 0 } . 9 9 9 )$ , the omitted term $1 / ( 1 - \beta _ { 1 } ^ { t } )$ converges to its limit of 1 much more rapidly than the retained term $\sqrt { 1 - \beta _ { 2 } ^ { t } }$ . Finally, removing this term effectively implements a learning rate warm-up, a common and beneficial practice, while retaining the correction for $v _ { t , i }$ prevents an undesirably large initial step size that could lead to training instability.

Equivalence of Quantization Schemes. A subtle but crucial aspect of our setup is the object of quantization. Our theoretical framework analyzes the quantization of weighted-sum moments $( \mathbf { m } _ { t } , \mathbf { v } _ { t } )$ , while a practical implementation would quantize the standard weighted-average moments $( \widetilde { \mathbf { m } } _ { t } , \widetilde { \mathbf { v } } _ { t } )$ . We now prove that these two approaches are, in fact, analytically equivalent.

To establish this rigorously, we first abstract the core dynamic behavior into a general mathematical lemma. We will show that two discrete-time systems, representing the weighted-sum and weightedaverage accumulation methods under relative error perturbations, are analytically indistinguishable. We will then apply this result to the specific case of Quantized Adam.

Lemma A.1 (Equivalence of Perturbed Dynamical Systems). Consider two scalar sequences $\{ a _ { k } \} _ { k \ge 0 }$ and $\{ c _ { k } \} _ { k \ge 0 }$ evolving according to the following dynamics for $k \geq 1$ , with initial conditions $a _ { 0 } = c _ { 0 } = 0 \colon$ :

$$
a _ {k} = \beta \left(a _ {k - 1} + d _ {k - 1}\right) + b _ {k} \tag {A.4}
$$

$$
c _ {k} = \beta \left(c _ {k - 1} + e _ {k - 1}\right) + (1 - \beta) b _ {k} \tag {A.5}
$$

where $\beta \in ( 0 , 1 )$ is a decay factor, $\left\{ b _ { k } \right\}$ is an external input sequence, and $\{ d _ { k } \} , \{ e _ { k } \}$ are perturbation sequences. These perturbations are bounded by a relative error model with factor $q \in [ 0 , 1 )$ :

$$
| d _ {k - 1} | \leq q | a _ {k - 1} | \quad \text {a n d} \quad | e _ {k - 1} | \leq q | c _ {k - 1} |. \tag {A.6}
$$

Then, the sequence $\left\{ c _ { k } \right\}$ and the scaled sequence $\{ a _ { k } ^ { \prime } \} \triangleq ( 1 - \beta ) a _ { k }$ are analytically equivalent. Specifically, they follow identical recurrence relations where their respective perturbation terms satisfy identical relative error bounds with respect to their own states.

Proof. To prove the equivalence, we derive the recurrence relation for the scaled sequence $\{ a _ { k } ^ { \prime } \}$ and compare its structure and error properties to that of $\left\{ c _ { k } \right\}$ .

Step 1: Derive the recurrence for $\{ a _ { k } ^ { \prime } \}$ . Starting from the definition $a _ { k } ^ { \prime } = ( 1 - \beta ) a _ { k }$ and substituting the dynamics from $( \mathsf { A } . 4 )$ :

$$
\begin{array}{l} a _ {k} ^ {\prime} = (1 - \beta) \left[ \beta \left(a _ {k - 1} + d _ {k - 1}\right) + b _ {k} \right] \\ = \beta (1 - \beta) a _ {k - 1} + \beta (1 - \beta) d _ {k - 1} + (1 - \beta) b _ {k}. \\ \end{array}
$$

Now, we replace $a k _ { - 1 }$ with $a _ { k - 1 } ^ { \prime } / ( 1 - \beta )$ :

$$
\begin{array}{l} a _ {k} ^ {\prime} = \beta (1 - \beta) \left(\frac {a _ {k - 1} ^ {\prime}}{1 - \beta}\right) + \beta (1 - \beta) d _ {k - 1} + (1 - \beta) b _ {k} \\ = \beta a _ {k - 1} ^ {\prime} + \beta (1 - \beta) d _ {k - 1} + (1 - \beta) b _ {k}. \\ \end{array}
$$

Step 2: Compare recurrence structures. Let us place the recurrence relations for $\left\{ c _ { k } \right\}$ and $\{ a _ { k } ^ { \prime } \}$ side-by-side:

$$
\begin{array}{l} c _ {k} = \beta c _ {k - 1} + \beta e _ {k - 1} + (1 - \beta) b _ {k} \\ a _ {k} ^ {\prime} = \beta a _ {k - 1} ^ {\prime} + \beta (1 - \beta) d _ {k - 1} + (1 - \beta) b _ {k}. \\ \end{array}
$$

Both sequences share the identical structure: $X _ { k } = \beta X _ { k - 1 } +$ Perturbatio $\displaystyle \boldsymbol { \mathrm { 1 } } _ { k } + ( 1 - \beta ) b _ { k }$ . The only difference lies in the form of their respective perturbation terms.

Step 3: Compare relative bounds of the perturbation terms. The equivalence hinges on whether these different perturbation terms satisfy the same relative error property with respect to their own system’s state.

For system $\left\{ c _ { k } \right\}$ , the perturbation term is $\beta e _ { k - 1 }$ . Using the bound from $( \mathbf { A } . 6 )$ :

$$
| \mathrm {P e r t u r b a t i o n} _ {c} | = | \beta e _ {k - 1} | = \beta | e _ {k - 1} | \leq \beta q | c _ {k - 1} |.
$$

For system $\{ a _ { k } ^ { \prime } \}$ , the effective perturbation term is $\beta ( 1 - \beta ) d _ { k - 1 }$ . Using the bound from $( \mathbf { A } . 6 )$ and the scaling relationship $a _ { k - 1 } \overset { - } { = } a _ { k - 1 } ^ { \prime } / ( 1 - \beta )$ :

$$
| \mathrm {P e r t u r b a t i o n} _ {a} | = | \beta (1 - \beta) d _ {k - 1} | = \beta (1 - \beta) | d _ {k - 1} | \leq \beta (1 - \beta) q | a _ {k - 1} | = \beta (1 - \beta) q \frac {| a _ {k - 1} ^ {\prime} |}{1 - \beta} = \beta q | a _ {k - 1} ^ {\prime} |.
$$

Conclusion of Proof. Both systems, $\left\{ c _ { k } \right\}$ and the scaled $\{ a _ { k } ^ { \prime } \}$ , adhere to the same mathematical dynamics. Their evolution is governed by an identical recurrence structure, and their respective perturbation terms are bounded by the exact same relative factor $\beta q$ with respect to their own previous state. Therefore, from an analytical standpoint, the two systems are indistinguishable. Any conclusion regarding the long-term behavior $( \mathrm { e . g . }$ ., convergence, stability) of $\left\{ c _ { k } \right\}$ under its perturbation model will apply directly to $\{ a _ { k } ^ { \prime } \}$ (and thus proportionally to $\{ a _ { k } \} )$ under its own perturbation model. □

With Lemma A.1 established, we can now apply this general result to our specific case of Quantized Adam. The weighted-sum moment $\mathbf { m } _ { t }$ from our analysis corresponds to the abstract sequence $\{ a _ { k } \}$ , while the standard weighted-average moment $\widetilde { \mathbf { m } } _ { t }$ corresponds to $\left\{ c _ { k } \right\}$ . The gradient term $\mathbf { g } _ { t }$ corresponds to $\left\{ b _ { k } \right\}$ e, and the relative quantization errors in both schemes are modeled by the perturbations $\{ d _ { k } \}$ and $\{ e _ { k } \}$ with the bound factor $q .$

Lemma A.1 thus formally proves that analyzing the quantization of our weighted-sum moment mt is analytically equivalent to analyzing the quantization of the standard weighted-average moment $\widetilde { \mathbf { m } } _ { t }$ . This rigorously justifies our proof strategy and ensures that our theoretical findings are directly relevant to practical implementations of Quantized Adam. A parallel argument holds for the second moments $\mathbf { v } _ { t }$ and $\widetilde { \mathbf { v } } _ { t }$ with decay factor $\beta _ { 2 }$ .

# A.2 DETAILED PROOF

To systematically analyze the effects of quantization, we begin by isolating the different sources of error. We introduce auxiliary moment estimates, $m _ { t , i } ^ { \prime }$ and $v _ { t , i } ^ { \bar { \prime } }$ , which are defined to incorporate the quantization error from the stochastic gradient, $\delta _ { t , i }$ , but are themselves assumed to be stored with perfect precision. Their dynamics are given by:

$$
\begin{array}{l} m _ {t, i} ^ {\prime} = \beta_ {1} m _ {t - 1, i} ^ {\prime} + \left(\nabla_ {i} f _ {t} \left(\mathbf {w} _ {t - 1}\right) + \delta_ {t, i}\right) \tag {A.7} \\ v _ {t, i} ^ {\prime} = \beta_ {2} v _ {t - 1, i} ^ {\prime} + (\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}) ^ {2} \\ \end{array}
$$

Throughout the following proof we note $\mathbb { E } _ { t - 1 } \left[ \cdot \right]$ the conditional expectation with respect to $f _ { 1 } , \ldots , f _ { t - 1 }$ . In particular, $\mathbf { w } _ { t - 1 } , \mathbf { v } _ { t - 1 }$ is deterministic knowing $f _ { 1 } , \ldots , f _ { t - 1 }$ . With slightly abuse of notation in the detailed proof, We introduce

$$
\mathcal {G} _ {t} = \nabla F (\mathbf {w} _ {t - 1}) \quad \text {a n d} \quad \mathbf {g} _ {t} = \nabla f _ {t} (\mathbf {w} _ {t - 1}). \tag {A.8}
$$

We introduce the update ${ \mathbf { u } } _ { t } \in \mathbb { R } ^ { d }$ , as well as the update without momentum $\mathbf { U } _ { t } \in \mathbb { R } ^ { d } ;$ :

$$
u _ {t, i} = \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}} \quad \text {a n d} \quad U _ {t, i} = \frac {g _ {t , i} + \delta_ {t , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}. \tag {A.9}
$$

For any $k \in \mathbb N$ with $k < t ,$ , we define $\widetilde { v } _ { t , k } \in \mathbb { R } ^ { d } \}$ y

$$
\widetilde {v} _ {t, k, i} = \beta_ {2} ^ {k} v _ {t - k, i} ^ {\prime} + \mathbb {E} _ {t - k} \left[ \sum_ {j = t - k + 1} ^ {t} \beta_ {2} ^ {t - j} (g _ {j, i} + \delta_ {j, i}) ^ {2} \right], \tag {A.10}
$$

i.e. the contribution from the k last gradients are replaced by their expected value for know values of $f _ { 1 } , \ldots , f _ { t - k - 1 }$ .

Using the smoothness of $F ,$ , we have

$$
F (\mathbf {w} _ {t}) \leq F (\mathbf {w} _ {t - 1}) - \eta_ {t} \mathcal {G} _ {t} ^ {T} \mathbf {u} _ {t} + \frac {\eta_ {t} ^ {2} L}{2} | | \mathbf {u} _ {t} | | _ {2} ^ {2}.
$$

The overall motivation of our proof is to find a lower bound for $\eta _ { t } \mathcal { G } _ { t } ^ { T } \mathbf { u } _ { t }$

$$
\mathcal {G} _ {t} ^ {T} \mathbf {u} _ {t} = \sum_ {i \in [ d ]} \mathcal {G} _ {t, i} \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}} \tag {A.11}
$$

We can rewrite $\mathcal { G } _ { t } ^ { T } \mathbf { u } _ { t }$ as:

$$
\sum_ {i \in [ d ]} \mathcal {G} _ {t, i} \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}} = \underbrace {(\sum_ {i \in [ d ]} \mathcal {G} _ {t , i} \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}} - \sum_ {i \in [ d ]} \mathcal {G} _ {t , i} \frac {m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}})} _ {A} + \underbrace {\sum_ {i \in [ d ]} \mathcal {G} _ {t , i} \frac {m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}} _ {B} \tag {A.12}
$$

Here, Term A represents the error component arising from the quantization of the momentum accumulators $( \mathbf { m } _ { t } , \mathbf { v } _ { t } )$ , while Term B represents the behavior of the update driven by an ideal accumulator.

Now we can bound term A. We split A into two parts as before:

$$
| A | \leq \underbrace {\left| \sum_ {i \in [ d ]} \mathcal {G} _ {t , i} \frac {m _ {t , i} - m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i}}} \right|} _ {A _ {1}} + \underbrace {\left| \sum_ {i \in [ d ]} \mathcal {G} _ {t , i} \left(\frac {m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i}}} - \frac {m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}\right) \right|} _ {A _ {2}} \tag {A.13}
$$

The first term, $A _ { 1 } ,$ , which arises from the quantization noise on the first moment m, is bounded using Lemma A.3 (with $q = q _ { M } )$ and Lemma $_ { \mathrm { A . 5 \div } }$

$$
\begin{array}{l} | A _ {1} | \leq \sum_ {i \in [ d ]} R \frac {\left| m _ {t , i} - m _ {t , i} ^ {\prime} \right|}{\sqrt {v _ {t , i}}} \\ \leq R \sum_ {i \in [ d ]} \frac {\sum_ {k = 0} ^ {t} \left(\beta_ {1} ^ {t - k} \left((1 + q _ {M}) ^ {t - k} - 1\right)\right) \left| \nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k , i} \right|}{\sqrt {\sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} (1 - q _ {V}) ^ {t - k} \left(\nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k , i}\right) ^ {2}}} \leq q _ {M} \cdot d R \cdot C _ {q} \quad \tag {A.14} \\ \end{array}
$$

where $\begin{array} { r } { C _ { q } = \frac { \sqrt { r ^ { \prime } ( 1 + r ^ { \prime } ) } } { ( 1 + q _ { M } ) ( 1 - r ^ { \prime } ) ^ { 3 / 2 } } \mathrm { a n d } r ^ { \prime } = \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } \end{array}$ .

For the second term, $A _ { 2 } .$ we use the bound on the gradient $| | \mathcal { G } _ { t } | | _ { \infty } \leq R$ and apply Lemma A.2, which requires a case analysis.

$$
| A _ {2} | \leq \sum_ {i \in [ d ]} R | m _ {t, i} ^ {\prime} | \left| \frac {1}{\sqrt {\epsilon + v _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right|
$$

$$
\leq \sum_ {i \in [ d ]} R \left| m _ {t, i} ^ {\prime} \right| \max  \left\{\frac {1}{\sqrt {\epsilon + L B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}, \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} - \frac {1}{\sqrt {\epsilon + U B _ {t , i}}} \right\} \tag {A.15}
$$

Let $g _ { k , i } = \nabla _ { i } f _ { k } ( \mathbf { w } _ { k - 1 } ) + \delta _ { k , i }$ . We analyze the two terms inside the max for a single coordinate i.

Case I (Deviation from Lower Bound): Following the approximation in the provided sketch, we have

$$
\begin{array}{l} | m _ {t, i} ^ {\prime} | \left(\frac {1}{\sqrt {\epsilon + L B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}\right) = | m _ {t, i} ^ {\prime} | \left(\frac {v _ {t , i} ^ {\prime} - L B _ {t , i}}{\sqrt {\epsilon + L B _ {t , i}} \sqrt {\epsilon + v _ {t , i} ^ {\prime}} (\sqrt {\epsilon + L B _ {t , i}} + \sqrt {\epsilon + v _ {t , i} ^ {\prime}})}\right) \\ = \frac {| m _ {t , i} ^ {\prime} |}{\sqrt {\epsilon + L B _ {t , i}}} \frac {v _ {t , i} ^ {\prime} - L B _ {t , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}} (\sqrt {\epsilon + L B _ {t , i}} + \sqrt {\epsilon + v _ {t , i} ^ {\prime}})} \\ \leq \frac {\left| m _ {t , i} ^ {\prime} \right|}{\sqrt {\epsilon + L B _ {t , i}}} \frac {v _ {t , i} ^ {\prime} - L B _ {t , i}}{\epsilon + v _ {t , i} ^ {\prime}} \\ = \frac {\sum_ {k = 0} ^ {t} \beta_ {1} ^ {t - k} \left| g _ {k , i} + \delta_ {k , i} \right|}{\sqrt {\epsilon + \sum_ {k = 0} ^ {t} \left(\beta_ {2} \left(1 - q _ {V}\right)\right) ^ {t - k} \left(g _ {k , i} + \delta_ {k , i}\right) ^ {2}}} \cdot \frac {\sum_ {k = 0} ^ {t} \left(\beta_ {2} ^ {t - k} - \left(\beta_ {2} \left(1 - q _ {V}\right)\right) ^ {t - k}\right) \left(g _ {k , i} + \delta_ {k , i}\right) ^ {2}}{\epsilon + \sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} \left(g _ {k , i} + \delta_ {k , i}\right) ^ {2}} \tag {A.16} \\ \end{array}
$$

second fraction is a ratio of weighted sums The first fraction is bounded by Lemma A.4: $\frac { \sum _ { k = 0 } ^ { t } ( \beta _ { 2 } ^ { k } - ( \beta _ { 2 } ( 1 - q _ { V } ) ) ^ { k } ) a _ { t - k , i } } { \epsilon + \sum _ { k = 0 } ^ { t } \beta _ { 2 } ^ { k } a _ { t - k , i } }$ $\begin{array} { r } { \frac { \sum _ { k = 0 } ^ { t } \beta _ { 1 } ^ { k } | a _ { t - k , i } | } { \sqrt { \epsilon + \sum _ { k = 0 } ^ { t } ( \beta _ { 2 } ( 1 - q _ { V } ) ) ^ { k } a _ { t - k , i } } } \leq \frac { 1 } { \sqrt { 1 - \beta _ { 1 } ^ { 2 } / ( \beta _ { 2 } ( 1 - q _ { V } ) ) } } } \end{array}$ Ptk=0 βk1 |at−k,i| 1−β21 /(β2(1−qV )). This ratio is bounded by ≤ The the maximum ratio of its coefficients:

$$
\max _ {k \in \{0, \dots , t \}} \frac {\beta_ {2} ^ {k} - \left(\beta_ {2} (1 - q _ {V})\right) ^ {k}}{\beta_ {2} ^ {k}} = \max _ {k \in \{0, \dots , t \}} \left(1 - \left(1 - q _ {V}\right) ^ {k}\right) = 1 - \left(1 - q _ {V}\right) ^ {t}.
$$

Combining these bounds, the term for Case I is bounded by √ 11−β21 /(β2(1−qV )) (1 − (1 − qV )t). $\begin{array} { r } { \frac { 1 } { \sqrt { 1 - \beta _ { 1 } ^ { 2 } / ( \beta _ { 2 } ( 1 - q _ { V } ) ) } } ( 1 - ( 1 - q _ { V } ) ^ { t } ) } \end{array}$

Case II (Deviation from Upper Bound): Similarly, we bound the second term:

$$
| m _ {t, i} ^ {\prime} | \left(\frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} - \frac {1}{\sqrt {\epsilon + U B _ {t , i}}}\right) \leq \frac {| m _ {t , i} ^ {\prime} |}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \frac {U B _ {t , i} - v _ {t , i} ^ {\prime}}{\epsilon + U B _ {t , i}}
$$

Applying Lemma A.4 and the maximum ratio:

$$
\leq \frac {1}{\sqrt {1 - \beta_ {1} ^ {2} / \beta_ {2}}} \cdot \left(1 - \left(1 + q _ {V}\right) ^ {- t}\right)
$$

Comparing the bounds from the two cases, the bound from Case I is larger since $1 - ( 1 - q _ { V } ) ^ { t } >$ $1 - ( 1 + q _ { V } ) ^ { - t }$ and the denominator term $\sqrt { 1 - \beta _ { 1 } ^ { 2 } / ( \beta _ { 2 } ( 1 - q _ { V } ) ) }$ is smaller than $\sqrt { 1 - \beta _ { 1 } ^ { 2 } / \beta _ { 2 } }$ . Therefore, taking the maximum and summing over d dimensions:

$$
\left| A _ {2} \right| \leq \sum_ {i \in [ d ]} R \frac {1 - \left(1 - q _ {V}\right) ^ {t}}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} \left(1 - q _ {V}\right)}}} = \frac {d R \left(1 - \left(1 - q _ {V}\right) ^ {t}\right)}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} \left(1 - q _ {V}\right)}}} \tag {A.17}
$$

Combining the bounds for $\left| A _ { 1 } \right|$ and $| A _ { 2 } |$ , we can get the bound for term A:

$$
| A | \leq | A _ {1} | + | A _ {2} | \leq q _ {M} \cdot d R \cdot C _ {q} + \frac {d R (1 - (1 - q _ {V}) ^ {t})}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \triangleq Q (t) \tag {A.18}
$$

Now we move on to bound Term B. Let us now focus on bounding Term B from (A.12). By expanding the definition of the first moment estimate $m _ { t , i } ^ { \prime } ,$ we can decompose Term B into two parts, which we will call Term C and Term D:

$$
\sum_ {i \in [ d ]} \mathcal {G} _ {t, i} \frac {m _ {t , i} ^ {\prime}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} = \sum_ {i \in [ d ]} \mathcal {G} _ {t, i} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \tag {A.19}
$$

$$
= \underbrace {\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathcal {G} _ {t - k , i} \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}} _ {C} + \underbrace {\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \left(\mathcal {G} _ {t , i} - \mathcal {G} _ {t - k , i}\right) \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}} _ {D}. \tag {A.20}
$$

The magnitude of Term D, which captures the error from gradient drift, is bounded by Lemma A.8:

$$
| D | \leq \frac {\eta_ {t} ^ {2} L ^ {2} \sqrt {1 - \beta_ {1}}}{4 (1 + q _ {G}) R} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) + \frac {(1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}. \tag {A.21}
$$

For Term C, we establish a lower bound on its expectation in Lemma A.9:

$$
\begin{array}{l} \mathbb {E} \left[ C \right] \geq \frac {1}{2} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right]\right) - \frac {2 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} \mathbb {E} \left[ | | \mathbf {U} _ {t - k} | | _ {2} ^ {2} \right]\right) \\ - d \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k}. \tag {A.22} \\ \end{array}
$$

where $\begin{array} { r } { M _ { t - k } = \frac { q _ { G } R ^ { 2 } + L q _ { W } R | | \mathbf { w } _ { t - k - 1 } | | _ { 2 } } { \sqrt { \epsilon } } } \end{array}$ . Injecting (A.22) ,(A.21)and (A.20) into (A.12) . We get the final lower bound for $\mathcal { G } _ { t } ^ { T } \mathbf { u } _ { t } \colon$

$$
\begin{array}{l} \mathbb {E} \left[ \sum_ {i \in [ d ]} \mathcal {G} _ {t, i} \frac {m _ {t , i}}{\sqrt {\epsilon + v _ {t , i}}} \right] \geq \frac {1}{2} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right]\right) - Q (t) - d \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k} \\ - \frac {\eta_ {t} ^ {2} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) - \frac {3 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}\right). \tag {A.23} \\ \end{array}
$$

Now lets look back at:

$$
F (\mathbf {w} _ {t}) \leq F (\mathbf {w} _ {t - 1}) - \eta_ {t} \mathcal {G} _ {t} ^ {T} \mathbf {u} _ {t} + \frac {\eta_ {t} ^ {2} L}{2} | | \mathbf {u} _ {t} | | _ {2} ^ {2}.
$$

inject (A.23) into it:

$$
\begin{array}{l} \mathbb {E} \left[ F (\mathbf {w} _ {t}) \right] \leq \mathbb {E} \left[ F (\mathbf {w} _ {t - 1}) \right] - \frac {\eta_ {t}}{2} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right]\right) + \frac {\eta_ {t} ^ {2} L}{2} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right] + \eta_ {t} Q (t) + \eta_ {t} d \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k} \\ + \frac {\eta_ {t} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) + \frac {3 \eta_ {t} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}\right). \tag {A.24} \\ \end{array}
$$

We have for any $k \in \mathbb { N } , k < t ,$ and any coordinate $\begin{array} { r } { i \in [ d ] , \sqrt { \epsilon + \widetilde v _ { t , k + 1 , i } } \leq ( 1 + q _ { G } ) R \sqrt { \sum _ { j = 0 } ^ { t - 1 } \beta _ { 2 } ^ { j } } . } \end{array}$

Introducing $\begin{array} { r } { \Omega _ { t } = \sqrt { \sum _ { j = 0 } ^ { t - 1 } \beta _ { 2 } ^ { j } } } \end{array}$ , we have

$$
\begin{array}{l} \mathbb {E} \left[ F (\mathbf {w} _ {t}) \right] \leq \mathbb {E} \left[ F (\mathbf {w} _ {t - 1}) \right] - \frac {\eta_ {t}}{2 (1 + q _ {G}) R \Omega_ {t}} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ | | \mathcal {G} _ {t - k} | | _ {2} ^ {2} \right] + \frac {\eta_ {t} ^ {2} L}{2} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right] + \eta_ {t} Q (t) + \eta_ {t} d \mathbb {E} \left[ \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k} \right] \\ + \frac {\eta_ {t} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) + \frac {3 \eta_ {t} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}\right). \tag {A.25} \\ \end{array}
$$

Now summing over all iterations $t \in [ T ]$ for $T \in \mathbb { N } ^ { * }$ , and $\eta _ { t }$ is non-decreasing, as well the fact that $F$ is bounded below by $F _ { * }$ , we get

$$
\begin{array}{l} \underbrace {\frac {1}{2 (1 + q _ {G}) R} \sum_ {t = 1} ^ {T} \frac {\eta_ {t}}{\Omega_ {t}} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ | | \mathcal {G} _ {t - k} | | _ {2} ^ {2} \right]} _ {\widetilde {A}} \leq F (\mathbf {w} _ {0}) - F _ {*} + \underbrace {\frac {\eta_ {T} ^ {2} L}{2} \sum_ {t = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right]} _ {\widetilde {B}} + \underbrace {\eta_ {T} \sum_ {t = 1} ^ {T} Q (t)} _ {E _ {Q}} + \underbrace {\eta_ {T} d \sum_ {t = 1} ^ {T} \mathbb {E} \left[ \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k} \right]} _ {M} \\ + \underbrace {\frac {\eta_ {T} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \sum_ {t = 1} ^ {T} \sum_ {l = 1} ^ {t - 1} \mathbb {E} \left[ | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \right] \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}} _ {\tilde {C}} + \underbrace {\frac {3 \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {t = 1} ^ {T} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} \mathbb {E} \left[ | | \mathbf {U} _ {t - k} | | _ {2} ^ {2} \right]} _ {\tilde {D}}. \tag {A.26} \\ \end{array}
$$

First lets bound Term ${ \overset { \sim } { A } } .$ We have $\eta _ { t } = ( 1 - \beta _ { 1 } ) \Omega _ { t } \eta$ . Thus, we can simplify the $\widetilde { A }$ term from (A.26), also using the usual change of index $j = t - k ,$ , to get

$$
\begin{array}{l} \widetilde {A} = \frac {1}{2 (1 + q _ {G}) R} \sum_ {t = 1} ^ {T} \frac {\eta_ {t}}{\Omega_ {t}} \sum_ {j = 1} ^ {t} \beta_ {1} ^ {t - j} \mathbb {E} \left[ | | \mathcal {G} _ {j} | | _ {2} ^ {2} \right] \\ = \frac {\eta (1 - \beta_ {1})}{2 (1 + q _ {G}) R} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathcal {G} _ {j} | | _ {2} ^ {2} \right] \sum_ {t = j} ^ {T} \beta_ {1} ^ {t - j} \\ = \frac {\eta}{2 (1 + q _ {G}) R} \sum_ {j = 1} ^ {T} (1 - \beta_ {1} ^ {T - j + 1}) \mathbb {E} \left[ | | \mathcal {G} _ {j} | | _ {2} ^ {2} \right] \\ = \frac {\eta}{2 (1 + q _ {G}) R} \sum_ {j = 1} ^ {T} (1 - \beta_ {1} ^ {T - j + 1}) \mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {j - 1}) | | _ {2} ^ {2} \right] \\ = \frac {\eta}{2 \left(1 + q _ {G}\right) R} \sum_ {j = 0} ^ {T - 1} \left(1 - \beta_ {1} ^ {T - j}\right) \mathbb {E} \left[ \left\| \nabla F (\mathbf {w} _ {j}) \right\| _ {2} ^ {2} \right]. \tag {A.27} \\ \end{array}
$$

To establish our convergence guarantee, we analyze the expected gradient norm at a randomly selected iteration $\tau ,$ drawn from the set $\{ 0 , \ldots , T - 1 \}$ . The selection is not uniform but is instead weighted to properly account for the influence of the momentum term over the iterations. The probability of selecting a specific iteration t is defined as:

$$
\forall t \in \{0, \dots , T - 1 \}, \quad \mathbb {P} (\tau = t) \propto 1 - \beta_ {1} ^ {T - t}. \tag {A.28}
$$

We can notice that

$$
\sum_ {j = 0} ^ {T - 1} (1 - \beta_ {1} ^ {T - j}) = T - \beta_ {1} \frac {1 - \beta_ {1} ^ {T}}{1 - \beta_ {1}} \geq T - \frac {\beta_ {1}}{1 - \beta_ {1}}. \tag {A.29}
$$

Introducing

$$
\widetilde {T} = T - \frac {\beta_ {1}}{1 - \beta_ {1}}, \tag {A.30}
$$

we then have

$$
\widetilde {A} \geq \frac {\eta \widetilde {T}}{2 (1 + q _ {G}) R} \mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right]. \tag {A.31}
$$

Next looking at ${ \widetilde { B } } ,$ we apply Lemma A.13,

$$
\widetilde {B} \leq B ^ {\prime} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right) \tag {A.32}
$$

with

$$
B ^ {\prime} = \frac {d \eta_ {T} ^ {2} L}{2 \left(1 - \beta_ {1} \left(1 + q _ {M}\right)\right) \left(1 - \frac {\beta_ {1} \left(1 + q _ {M}\right)}{\beta_ {2} \left(1 - q _ {V}\right)}\right)}. \tag {A.33}
$$

Then looking at $\widetilde { C }$ and introducing the change of index $j = t - l ,$

$$
\begin{array}{l} \widetilde {C} = \frac {\eta_ {T} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \sum_ {t = 1} ^ {T} \sum_ {j = 1} ^ {t} \mathbb {E} \left[ | | \mathbf {u} _ {j} | | _ {2} ^ {2} \right] \sum_ {k = t - j} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k} \\ = \frac {\eta_ {T} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {j} | | _ {2} ^ {2} \right] \sum_ {t = j} ^ {T} \sum_ {k = t - j} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k} \\ = \frac {\eta_ {T} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {j} | | _ {2} ^ {2} \right] \sum_ {k = 0} ^ {T - 1} \beta_ {1} ^ {k} \sqrt {k} \sum_ {t = j} ^ {j + k} 1 \\ = \frac {\eta_ {T} ^ {3} L ^ {2}}{4 (1 + q _ {G}) R} \sqrt {1 - \beta_ {1}} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {j} | | _ {2} ^ {2} \right] \sum_ {k = 0} ^ {T - 1} \beta_ {1} ^ {k} \sqrt {k} (k + 1) \\ \leq \frac {\eta_ {T} ^ {3} L ^ {2}}{(1 + q _ {G}) R} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {j} | | _ {2} ^ {2} \right] \frac {\beta_ {1}}{(1 - \beta_ {1}) ^ {2}}. \tag {A.34} \\ \end{array}
$$

using Lemma A.12. Finally, using Lemma A.13, we get

$$
\widetilde {C} \leq C ^ {\prime} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right). \tag {A.35}
$$

with

$$
C ^ {\prime} = \frac {d \eta_ {T} ^ {3} L ^ {2} \beta_ {1}}{(1 + q _ {G}) R (1 - \beta_ {1}) ^ {2} (1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})})}. \tag {A.36}
$$

introducing the same change of index $j = t - k$ for ${ \widetilde { D } } ,$ we get

$$
\begin{array}{l} \widetilde {D} = \frac {3 \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {t = 1} ^ {T} \sum_ {j = 1} ^ {t} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {t - j} \sqrt {1 + t - j} \mathbb {E} \left[ | | \mathbf {U} _ {j} | | _ {2} ^ {2} \right] \\ = \frac {3 \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {U} _ {j} | | _ {2} ^ {2} \right] \sum_ {t = j} ^ {T} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {t - j} \sqrt {1 + t - j} \\ \leq \frac {6 \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {j = 1} ^ {T} \mathbb {E} \left[ \left\| \mathbf {U} _ {j} \right\| _ {2} ^ {2} \right] \frac {1}{(1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2}}, \tag {A.37} \\ \end{array}
$$

using Lemma A.11. Finally, using Lemma A.10, we get

$$
\begin{array}{l} \widetilde {D} \leq \frac {6 \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}} (1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2}} \sum_ {i \in [ d ]} \left(\ln \left(1 + \frac {v _ {T , i} ^ {\prime}}{\epsilon}\right) - T \ln (\beta_ {2})\right) \\ \leq \frac {6 d \eta_ {T} (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}} (1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2})}\right) - T \ln (\beta_ {2})\right) \qquad \mathrm {(A . 3 8)} \\ \end{array}
$$

Then we rewrite the quantization error term $E _ { Q } \mathrm { : }$

$$
E _ {Q} = \eta_ {T} \sum_ {t = 1} ^ {T} \left(q _ {M} \cdot d R \cdot C _ {q} + \frac {d R (1 - (1 - q _ {V}) ^ {t})}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}}\right)
$$

$$
\begin{array}{l} = \eta_ {T} \left(\sum_ {t = 1} ^ {T} \left(q _ {M} \cdot d R \cdot C _ {q} + \frac {d R}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}}\right) - \sum_ {t = 1} ^ {T} \frac {d R \left(1 - q _ {V}\right) ^ {t}}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}}\right) \\ = \eta_ {T} \left(T \left(q _ {M} \cdot d R \cdot C _ {q} + \frac {d R}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}}\right) - \frac {d R}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \sum_ {t = 1} ^ {T} (1 - q _ {V}) ^ {t}\right) \\ = \eta_ {T} \left(T \cdot q _ {M} \cdot d R \cdot C _ {q} + \frac {T d R}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}} - \frac {d R}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \left(\frac {1 - q _ {V}}{q _ {V}} (1 - (1 - q _ {V}) ^ {T})\right)\right) \tag {A.39} \\ \end{array}
$$

Finally, we bound Term M using Lemma A.14:

$$
M \leq \frac {\eta_ {T} d T}{\sqrt {\epsilon} (1 - \beta_ {1})} \left(q _ {G} R ^ {2} + L q _ {W} R | | \mathbf {w} _ {0} | | _ {2}\right) + \frac {\eta_ {T} ^ {2} d ^ {\frac {3}{2}} L q _ {W} R T ^ {2}}{2 \sqrt {\epsilon} (1 - \beta_ {1}) \sqrt {1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}}, \tag {A.40}
$$

Now putting (A.31), (A.32), (A.35), (A.38), (A.39) and (A.40) together into (A.26) and noting that $\begin{array} { r } { \eta _ { T } \leq \eta \frac { 1 - \beta _ { 1 } } { \sqrt { 1 - \beta _ { 2 } } } } \end{array}$ , we get:

$$
\begin{array}{l} \mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right] \leq 2 (1 + q _ {G}) R \frac {F _ {0} - F _ {*}}{\eta \widetilde {T}} + \frac {E}{\widetilde {T}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2})}\right) - T \ln (\beta_ {2})\right) \\ + \frac {H}{\widetilde {T}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right) + \frac {Q (T)}{\widetilde {T}} \\ + \frac {2 (1 + q _ {G}) d T}{\widetilde {T} \sqrt {\epsilon (1 - \beta_ {2})}} \left(q _ {G} R ^ {3} + L q _ {W} R ^ {2} | | \mathbf {w} _ {0} | | _ {2}\right) + \frac {(1 - \beta_ {1}) d ^ {\frac {3}{2}} \eta L q _ {W} (1 + q _ {G}) R ^ {2} T ^ {2}}{\widetilde {T} \sqrt {\epsilon} (1 - \beta_ {2}) \sqrt {1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}}. \tag {A.41} \\ \end{array}
$$

with

$$
E = \frac {1 2 d ((1 + q _ {G}) R) ^ {2} \sqrt {1 - \beta_ {1}}}{(1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2} \sqrt {1 - \beta_ {2}}}
$$

$$
H = \frac {d \eta L (1 + q _ {G}) R (1 - \beta_ {1}) ^ {2}}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})} + \frac {2 d \eta^ {2} L ^ {2} \beta_ {1} (1 - \beta_ {1})}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2}) ^ {\frac {3}{2}}}
$$

$$
\begin{array}{l} Q (T) = \frac {2 (1 + q _ {G}) q _ {M} d R ^ {2} (1 - \beta_ {1}) T}{\sqrt {1 - \beta_ {2}}} \cdot \frac {\sqrt {r ^ {\prime} (1 + r ^ {\prime})}}{(1 + q _ {M}) (1 - r ^ {\prime}) ^ {3 / 2}} + \frac {2 (1 + q _ {G}) d R ^ {2} (1 - \beta_ {1}) T}{\sqrt {(1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})}} \\ - \frac {2 (1 + q _ {G}) d R ^ {2} (1 - \beta_ {1})}{\sqrt {(1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})}} \left(\frac {1 - q _ {V}}{q _ {V}} (1 - (1 - q _ {V}) ^ {T})\right) \\ \text {w h e r e} r ^ {\prime} = \frac {\beta_ {1} ^ {2} \left(1 + q _ {M}\right) ^ {2}}{\beta_ {2} \left(1 - q _ {V}\right)} \tag {A.42} \\ \end{array}
$$

For clarity in the main theorem statement, we can present a slightly looser but more accessible version of this bound. By noting that for a sufficiently large T , we have $\tilde { T } \geq T / 2$ , and

$$
\left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2})}\right) - T \ln (\beta_ {2})\right) <   \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right),
$$

we can state the simplified bound presented in Theorem 4.5:

$$
\mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right] \leq 4 (1 + q _ {G}) R \frac {F _ {0} - F _ {*}}{\eta T} + \frac {C}{T} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right)
$$

$$
+ \frac {\widetilde {Q} (T)}{T} + \frac {4 (1 + q _ {G}) d}{\sqrt {\epsilon (1 - \beta_ {2})}} \left(q _ {G} R ^ {3} + L q _ {W} R ^ {2} D\right) + \frac {2 (1 - \beta_ {1}) d ^ {\frac {3}{2}} \eta L q _ {W} (1 + q _ {G}) R ^ {2} T}{\sqrt {\epsilon} (1 - \beta_ {2}) \sqrt {1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}},
$$

with

$$
\begin{array}{l} C = \frac {2 4 d ((1 + q _ {G}) R) ^ {2} \sqrt {1 - \beta_ {1}}}{(1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2} \sqrt {1 - \beta_ {2}}} + \frac {2 d \eta L (1 + q _ {G}) R (1 - \beta_ {1}) ^ {2}}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})} \\ + \frac {4 d \eta^ {2} L ^ {2} \beta_ {1} (1 - \beta_ {1})}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2}) ^ {\frac {3}{2}}}, \\ \end{array}
$$

$$
\begin{array}{l} \widetilde {Q} (T) = \frac {4 (1 + q _ {G}) q _ {M} d R ^ {2} (1 - \beta_ {1}) T}{\sqrt {1 - \beta_ {2}}} \cdot \frac {\sqrt {r ^ {\prime} (1 + r ^ {\prime})}}{(1 + q _ {M}) (1 - r ^ {\prime}) ^ {3 / 2}} + \frac {4 (1 + q _ {G}) d R ^ {2} (1 - \beta_ {1}) T}{\sqrt {(1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})}} \\ - \frac {4 (1 + q _ {G}) d R ^ {2} (1 - \beta_ {1})}{\sqrt {(1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})}} \left(\frac {1 - q _ {V}}{q _ {V}} (1 - (1 - q _ {V}) ^ {T})\right) \\ \text {w h e r e} r ^ {\prime} = \frac {\beta_ {1} ^ {2} \left(1 + q _ {M}\right) ^ {2}}{\beta_ {2} \left(1 - q _ {V}\right)} \tag {A.43} \\ \end{array}
$$

Theory 4.5 states that under a specific schedule for the hyperparameters and a gradual reduction in quantization error, Quantized Adam achieves the same convergence rate as its full-precision counterpart. We prove this by performing a detailed asymptotic analysis of each term in the main bound from Theorem 4.5 as the total number of iterations $T \to \infty$ .

However, to perform a precise asymptotic analysis and derive the tightest possible convergence rate from our framework, we will now analyze the order of each component from the more detailed bound in A.41:

$$
\begin{array}{l} \mathbb {E} \left[ | | \nabla F (\operatorname {v e c} (\mathbf {W}) _ {\tau}) | | _ {2} ^ {2} \right] \leq \underbrace {2 (1 + q _ {G}) R \frac {F _ {0} - F _ {*}}{\eta \widetilde {T}}} _ {\text {T e r m 1}} \\ + \underbrace {\frac {1 2 d ((1 + q _ {G}) R) ^ {2} \sqrt {1 - \beta_ {1}}}{\widetilde {T} (1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2} \sqrt {1 - \beta_ {2}}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2})}\right) - T \ln (\beta_ {2})\right)} _ {\text {T e r m 2}} \\ + \underbrace {\frac {E}{\widetilde {T}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right)} _ {\text {T e r m 3}} \\ + \underbrace {\frac {Q (T)}{\widetilde {T}}} _ {\text {T e r m 4}} + \underbrace {\frac {2 (1 + q _ {G}) d T}{\widetilde {T} \sqrt {\epsilon (1 - \beta_ {2})}} \left(q _ {G} R ^ {3} + L q _ {W} R ^ {2} | | \mathrm {v e c} (\mathbf {W} _ {0}) | | _ {2}\right)} _ {\text {T e r m 5}} \\ + \underbrace {\frac {(1 - \beta_ {1}) d ^ {\frac {3}{2}} \eta L q _ {W} (1 + q _ {G}) R ^ {2} T ^ {2}}{\tilde {T} \sqrt {\epsilon} (1 - \beta_ {2}) \sqrt {1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}}} _ {\mathrm {T e r m 6}}. \\ \end{array}
$$

Our proof strategy is to analyze the asymptotic order of each term under the following scaling assumptions.

Scaling Assumptions. We adopt the scaling assumptions provided in the Theorem:

• Quantization Error Schedules: The quantization errors are annealed over time such that $q _ { G } =$ $\bar { \mathcal { O } } ( T ^ { - 1 } ) , q _ { M } = \mathcal { O } ( T ^ { - 1 } ) , q _ { W } = \mathcal { O } ( T ^ { - \frac { 1 } { 2 } } )$ , and $q _ { V } = \mathcal { O } ( T ^ { - 2 } )$ .

• Adam Hyperparameters: The learning rate and second-moment decay are set as $\eta = \Theta ( T ^ { - 1 / 2 } )$ and $1 - \beta _ { 2 } = \Theta ( 1 / T )$ , while $\beta _ { 1 }$ is treated as a constant.

Asymptotic Analysis of Bound Terms. We now analyze the order of magnitude for each of the six terms.

Term 1 (Initial Condition Term): This term is given by $\begin{array} { r } { T _ { 1 } = 2 ( 1 + q _ { G } ) R \frac { F _ { 0 } - F _ { * } } { \eta \widetilde { T } } } \end{array}$ ηT . We analyze the components of its denominator. The effective number of iterations is $\begin{array} { r } { \widetilde { T } = T - \frac { \beta _ { 1 } } { 1 - \beta _ { 1 } } = \Theta ( T ) } \end{array}$ 1−β1 . The learning rate scales as $\eta = \Theta ( T ^ { - 1 / 2 } )$ . The denominator thus scales as $\eta \widetilde { T } = \Theta ( T ^ { - 1 / 2 } ) \Theta ( T ) =$ $\Theta ( T ^ { 1 / 2 } )$ . Since all other quantities are constants and $q _ { G } \to 0 ,$ , the entire term scales as:

$$
T _ {1} = \Theta \left(\frac {1}{\eta \widetilde {T}}\right) = \Theta \left(\frac {1}{T ^ {1 / 2}}\right) = \Theta (T ^ {- 1 / 2}).
$$

Term 2 (First Logarithmic Term): This term is:

$$
T _ {2} = \frac {1 2 d ((1 + q _ {G}) R) ^ {2} \sqrt {1 - \beta_ {1}}}{\widetilde {T} (1 - \beta_ {1} / \beta_ {2}) ^ {3 / 2} \sqrt {1 - \beta_ {2}}} \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2})}\right) - T \ln (\beta_ {2})\right)
$$

The leading fraction’s order is determined by its denominator, $\widetilde { T } \sqrt { 1 - \beta _ { 2 } }$ . With ${ \widetilde { T } } = \Theta ( T )$ and $1 - \beta _ { 2 } = \Theta ( 1 / T )$ , we have $\sqrt { 1 - \beta _ { 2 } } = \Theta ( T ^ { - 1 / 2 } )$ e. Thus, the fraction scales as $\begin{array} { r } { \Theta ( \frac { 1 } { T \cdot T ^ { - 1 / 2 } } ) = } \end{array}$ $\Theta ( T ^ { - 1 / 2 } )$ . The term in the parenthesis scales as ln $\lfloor 1 + \Theta ( T ) ) - \Theta ( 1 ) = \Theta ( \ln T )$ . The overall order is:

$$
T _ {2} = \Theta \left(\frac {1}{\widetilde {T} \sqrt {1 - \beta_ {2}}}\right) \cdot \Theta (\ln T) = \Theta \left(T ^ {- 1 / 2}\right) \cdot \Theta (\ln T) = \Theta \left(\frac {\ln T}{\sqrt {T}}\right).
$$

Term 3 (Second Logarithmic Term): This term is $\begin{array} { r } { T _ { 3 } = \frac { E } { \tilde { T } } \left( \ln ( \ldots ) - T \ln ( \ldots ) \right) \quad } \end{array}$ . First, we determine the asymptotic order of E, which is defined as:

$$
E = \frac {d \eta L (1 + q _ {G}) R (1 - \beta_ {1}) ^ {2}}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2})} + \frac {2 d \eta^ {2} L ^ {2} \beta_ {1} (1 - \beta_ {1})}{(1 - \beta_ {1} (1 + q _ {M})) (1 - \frac {\beta_ {1} (1 + q _ {M})}{\beta_ {2} (1 - q _ {V})}) (1 - \beta_ {2}) ^ {\frac {3}{2}}}.
$$

For the first part of E, the numerator scales as $\eta = \Theta ( T ^ { - 1 / 2 } )$ and the denominator is dominated by $( 1 - \beta _ { 2 } ) = \Theta ( T ^ { - 1 } )$ . This part is $\Theta ( T ^ { - 1 / 2 } ) / \Theta ( T ^ { - 1 } ) = \Theta ( T ^ { 1 / 2 } )$ . For the second part, the numerator scales as $\eta ^ { 2 } = \Theta ( T ^ { - 1 } )$ and the denominator is dominated by $( 1 - \beta _ { 2 } ) ^ { 3 / 2 } = \Theta ( T ^ { - 3 / 2 } )$ . This part is $\Theta ( T ^ { - 1 } ) / \Theta ( T ^ { - 3 / 2 } ) = \Theta ( T ^ { 1 / 2 } )$ . Thus, $E = \Theta ( T ^ { 1 / 2 } )$ . The logarithmic part scales as $\Theta ( \ln { T } )$ , so the entire term scales as:

$$
T _ {3} = \Theta \left(\frac {E}{\widetilde {T}}\right) \cdot \Theta (\ln T) = \Theta \left(\frac {T ^ {1 / 2}}{T}\right) \cdot \Theta (\ln T) = \Theta \left(\frac {\ln T}{\sqrt {T}}\right).
$$

Term 4 (Moment Quantization Error): We rewrite this term as:

$$
T _ {4} = \frac {2 (1 + q _ {G}) d R ^ {2} T (1 - \beta_ {1})}{\widetilde {T} \sqrt {1 - \beta_ {2}}} Q, \tag {A.44}
$$

$\begin{array} { r } { \mathrm { w h e r e } Q = q _ { M } \cdot \frac { \sqrt { r ^ { \prime } ( 1 + r ^ { \prime } ) } } { ( 1 + q _ { M } ) ( 1 - r ^ { \prime } ) ^ { 3 / 2 } } + \frac { 1 } { \sqrt { 1 - \frac { \beta _ { 1 } ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } } - \frac { 1 } { T } \frac { 1 } { \sqrt { 1 - \frac { \beta _ { 1 } ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } } \left( \frac { 1 - q _ { V } } { q _ { V } } ( 1 - ( 1 - q _ { V } ) ^ { T } ) \right) . } \end{array}$

Our goal is to show that $T _ { 4 } = \mathcal { O } ( T ^ { - 1 / 2 } )$ .

First, the pre-factor has an asymptotic order of:

$$
\frac {2 (1 + q _ {G}) d R ^ {2} T (1 - \beta_ {1})}{\tilde {T} \sqrt {1 - \beta_ {2}}} = \Theta \left(\frac {T}{T \cdot T ^ {- 1 / 2}}\right) = \Theta (T ^ {1 / 2}).
$$

The core of the analysis thus lies in determining the order of $Q .$ . We can rewrite $Q$ by combining its second and third components:

$$
Q = q _ {M} \cdot \frac {\sqrt {r ^ {\prime} (1 + r ^ {\prime})}}{(1 + q _ {M}) (1 - r ^ {\prime}) ^ {3 / 2}} + \frac {1}{\sqrt {1 - \frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \left[ 1 - \frac {1}{T} \left(\frac {1 - q _ {V}}{q _ {V}} (1 - (1 - q _ {V}) ^ {T})\right) \right].
$$

The first part of Q is clearly O(qM ) = O(T −1). The common factor in the second part, √ 11−... $Q$ $\mathcal { O } ( q _ { M } ) = \mathcal { O } ( T ^ { - 1 } )$ $\frac { 1 } { \sqrt { 1 - \ldots } }$ converges to a constant as $T \to \infty$ , so it is $\mathcal { O } ( 1 )$ . The analysis therefore simplifies to finding the order of the bracketed term.

Let $x = q _ { V } = \mathcal { O } ( T ^ { - 2 } )$ . We perform a Taylor expansion on $( 1 - x ) ^ { T }$ :

$$
(1 - x) ^ {T} = 1 - T x + \frac {T (T - 1)}{2} x ^ {2} + \mathcal {O} (T ^ {3} x ^ {3}).
$$

This allows us to analyze the term inside the bracket:

$$
\begin{array}{l} 1 - \frac {1}{T} \left(\frac {1 - x}{x} (1 - (1 - x) ^ {T})\right) = 1 - \frac {1}{T} \frac {1 - x}{x} \left(T x - \frac {T (T - 1)}{2} x ^ {2} + \mathcal {O} (T ^ {3} x ^ {3})\right) \\ = 1 - \frac {1}{T} (1 - x) \left(T - \frac {T (T - 1)}{2} x + \mathcal {O} (T ^ {3} x ^ {2})\right) \\ = 1 - \frac {1}{T} \left(T - \frac {T (T - 1)}{2} x - T x + \mathcal {O} \left(T ^ {3} x ^ {2}\right)\right) \\ = 1 - \left(1 - \frac {T (T + 1)}{2 T} x + \mathcal {O} \left(T ^ {2} x ^ {2}\right)\right) \\ = \frac {T + 1}{2} x - \mathcal {O} (T ^ {2} x ^ {2}). \\ \end{array}
$$

Substituting back $x = q _ { V } = \mathcal { O } ( T ^ { - 2 } )$ , the bracketed term has an order of:

$$
\mathcal {O} (T \cdot q _ {V}) = \mathcal {O} (T \cdot T ^ {- 2}) = \mathcal {O} (T ^ {- 1}).
$$

Therefore, the entire second component of $Q$ is $\mathcal { O } ( 1 ) \cdot \mathcal { O } ( T ^ { - 1 } ) = \mathcal { O } ( T ^ { - 1 } )$ . Combining both components of $Q ,$ , we find its overall order:

$$
Q = \mathcal {O} (T ^ {- 1}) + \mathcal {O} (T ^ {- 1}) = \mathcal {O} (T ^ {- 1}).
$$

Finally, we compute the order of Term 4 by combining the pre-factor and $Q \mathrm { : }$ :

$$
T _ {4} = \Theta (T ^ {1 / 2}) \cdot \mathcal {O} (T ^ {- 1}) = \mathcal {O} (T ^ {- 1 / 2}).
$$

Term 5 (Initial W/G Quantization Error): This term is:

$$
T _ {5} = \frac {2 (1 + q _ {G}) d T}{\tilde {T} \sqrt {\epsilon (1 - \beta_ {2})}} \left(q _ {G} R ^ {3} + L q _ {W} R ^ {2} | | \mathrm {v e c} (\mathbf {W} _ {0}) | | _ {2}\right)
$$

The leading fraction scales as $\begin{array} { r } { \frac { T } { \widetilde { T } \sqrt { 1 - \beta _ { 2 } } } = \frac { \Theta ( T ) } { \Theta ( T ) \Theta ( T ^ { - 1 / 2 } ) } = \Theta ( T ^ { 1 / 2 } ) } \end{array}$ . The parenthesis scales with its dominant term $q _ { G } = \mathcal { O } ( T ^ { - 1 } )$ ). The total order is:

$$
T _ {5} = \Theta (T ^ {1 / 2}) \cdot \mathcal {O} (q _ {G} + q _ {W}) = \Theta (T ^ {1 / 2}) \cdot (\mathcal {O} (T ^ {- 1}) + \mathcal {O} (T ^ {- 2})) = \mathcal {O} (T ^ {- 1 / 2}).
$$

Term 6 (Weight Growth Quantization Error): This term is T6 = (1−β1)d 32 ηLqW (1+qG)R2T 2r 2 . $\begin{array} { r } { T _ { 6 } \ = \ \frac { ( 1 - \beta _ { 1 } ) d ^ { \frac { 3 } { 2 } } \eta L q _ { W } ( 1 + q _ { G } ) R ^ { 2 } T ^ { 2 } } { \widetilde { T } \sqrt { \epsilon } ( 1 - \beta _ { 2 } ) \sqrt { 1 - \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } } } \end{array}$

First, we analyze $\begin{array} { r } { \sqrt { \frac { 1 } { 1 - \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } } . \mathrm { A s } T  \infty } \end{array}$ , the denominator converges to the constant $1 - \beta _ { 1 } ^ { 2 }$ , so its contribution is $\mathcal { O } ( 1 )$ . The term’s order is determined by the scaling of its other components: $\eta = \Theta ( T ^ { - 1 / 2 } ) , q _ { W } = \mathcal { O } ( T ^ { - 2 } ) , \widetilde { T } = \Theta ( T )$ , and $( 1 - \beta _ { 2 } ) = \Theta ( T ^ { - 1 } )$ . The total order is:

$$
T _ {6} = \Theta \left(\frac {\eta \cdot q _ {W} \cdot T ^ {2}}{\widetilde {T} \cdot (1 - \beta_ {2})}\right) = \Theta \left(\frac {T ^ {- 1 / 2} \cdot T ^ {- 2} \cdot T ^ {2}}{T \cdot T ^ {- 1}}\right) = \Theta (T ^ {- 1 / 2}).
$$

Conclusion. By comparing the asymptotic orders of all terms, we identify those that converge to zero at the slowest rate, as they will dominate the overall convergence bound. The orders are:

• Term $1 , 4 , 5 , 6 \colon \mathcal { O } ( T ^ { - 1 / 2 } ) \mathrm { o r } \Theta ( T ^ { - 1 / 2 } ) .$ .   
• Term $2 , 3 \colon \Theta ( T ^ { - 1 / 2 } \ln { T } )$ .

The dominant terms are the second and third, which are of order $\Theta ( T ^ { - 1 / 2 } \ln { T } )$ . These terms form the bottleneck that determines the overall convergence rate. Thus, under the specified parameter schedule, the expected squared gradient norm converges to zero at the following rate:

$$
\mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right] = \Theta \left(\frac {\ln T}{\sqrt {T}}\right) = \widetilde {\mathcal {O}} \left(\frac {1}{\sqrt {T}}\right).
$$

This matches the known convergence rate for full-precision Adam.

Furthermore, we derive the convergence rate for the expected gradient norm, $\mathbb { E } \left[ | | \nabla F ( \mathbf { w } _ { \tau } ) | | _ { 2 } \right]$ , from the rate of its squared value. We use Jensen’s inequality, which states that for a convex function ϕ and a random variable $X , \phi ( \mathbb { E } [ X ] ) \leq \mathbb { E } [ \phi ( X ) ]$ ].

Let the random variable be $X = | | \nabla F ( \mathbf { w } _ { \tau } ) | | _ { 2 }$ and the convex function be $\phi ( x ) = x ^ { 2 }$ . Applying Jensen’s inequality yields:

$$
\left(\mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} \right]\right) ^ {2} \leq \mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right].
$$

By taking the square root of both sides, we obtain a bound on the expected norm:

$$
\mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} \right] \leq \sqrt {\mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} ^ {2} \right]}.
$$

Substituting our previously derived convergence rate:

$$
\begin{array}{l} \mathbb {E} \left[ | | \nabla F (\mathbf {w} _ {\tau}) | | _ {2} \right] \leq \sqrt {\tilde {\mathcal {O}} \left(\frac {1}{\sqrt {T}}\right)} \\ = \widetilde {\mathcal {O}} \left(\sqrt {T ^ {- 1 / 2}}\right) \\ = \widetilde {\mathcal {O}} \left(T ^ {- 1 / 4}\right). \\ \end{array}
$$

Thus, the expected gradient norm converges to zero at a rate of $\widetilde { \mathcal { O } } ( T ^ { - 1 / 4 } )$ . This finalizes the proof of the theorem.

# A.3 PROOF OF LEMMA A.2

Lemma A.2 (The value range of $v _ { t , i }$ and the upper bound of $\begin{array} { r } { | \frac { 1 } { \sqrt { \epsilon + v _ { t , i } } } - \frac { 1 } { \sqrt { \epsilon + v _ { t , i } ^ { \prime } } } | ) } \end{array}$ . Let $L B _ { t , i } =$ $\begin{array} { r l } { \sum _ { k = 0 } ^ { t } \beta _ { 2 } ^ { t - k } ( 1 - q _ { V } ) ^ { t - k } ( \nabla _ { i } f _ { k } ( \mathbf { w } _ { k - 1 } ) + \delta _ { k , i } ) ^ { 2 } } & { { } } \end{array}$ and $\begin{array} { r } { U B _ { t , i } = \sum _ { k = 0 } ^ { t } \beta _ { 2 } ^ { t - k } ( 1 + q _ { V } ) ^ { t - k } ( \nabla _ { i } f _ { k } ( \mathbf { w } _ { k - 1 } ) + } \end{array}$ $\delta _ { k , i } ) ^ { 2 }$ . We have:

$$
\sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} (1 - q _ {V}) ^ {t - k} (\nabla_ {i} f _ {k} (\mathbf {w} _ {k - 1}) + \delta_ {k, i}) ^ {2} \leq v _ {t, i} \leq \sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} (1 + q _ {V}) ^ {t - k} (\nabla_ {i} f _ {k} (\mathbf {w} _ {k - 1}) + \delta_ {k, i}) ^ {2} \tag {A.45}
$$

$$
\left| \frac {1}{\sqrt {\epsilon + v _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right| \leq \max  \left\{\frac {1}{\sqrt {\epsilon + L B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}, \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} - \frac {1}{\sqrt {\epsilon + U B _ {t , i}}} \right\} \tag {A.46}
$$

Proof. The proof consists of two parts.

Part 1: Bounding $v _ { t , i }$

The update rule for the second moment estimate is $v _ { t , i } = \beta _ { 2 } ( v _ { t - 1 , i } + \theta _ { t - 1 , i } ) + ( \nabla _ { i } f _ { t } ( \mathbf { w } _ { t - 1 } ) + \delta _ { t , i } ) ^ { 2 }$ . The quantization noise is assumed to be a relative error, bounded by $| \theta _ { t - 1 , i } | \leq q _ { V } | v _ { t - 1 , i } |$ . This implies that $( 1 - q _ { V } ) v _ { t - 1 , i } \leq v _ { t - 1 , i } + \theta _ { t - 1 , i } \leq ( 1 + q _ { V } ) v _ { t - 1 , i }$ .

Applying this to the update rule, we can establish the lower bound by recursively unrolling the inequality:

$$
\begin{array}{l} v _ {t, i} \geq \beta_ {2} (1 - q _ {V}) v _ {t - 1, i} + (\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}) ^ {2} \\ \geq \beta_ {2} (1 - q _ {V}) \left[ \beta_ {2} (1 - q _ {V}) v _ {t - 2, i} + \left(\nabla_ {i} f _ {t - 1} (\mathbf {w} _ {t - 2}) + \delta_ {t - 1, i}\right) ^ {2} \right] + \left(\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}\right) ^ {2} \\ = \dots \\ = \sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} \left(1 - q _ {V}\right) ^ {t - k} \left(\nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k, i}\right) ^ {2} \tag {A.47} \\ \end{array}
$$

Similarly, we can establish the upper bound:

$$
\begin{array}{l} v _ {t, i} \leq \beta_ {2} (1 + q _ {V}) v _ {t - 1, i} + \left(\nabla_ {i} f _ {t} (\mathbf {w} _ {t - 1}) + \delta_ {t, i}\right) ^ {2} \\ = \sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} \left(1 + q _ {V}\right) ^ {t - k} \left(\nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k, i}\right) ^ {2} \tag {A.48} \\ \end{array}
$$

This completes the proof of the first statement in the lemma.

# Part 2: Bounding the difference of the inverse square roots

Let $v _ { t , i } ^ { \prime }$ be the idealized second moment estimate, updated without the quantization noise θ. Its explicit form is:

$$
v _ {t, i} ^ {\prime} = \sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} \left(\nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k, i}\right) ^ {2} \tag {A.49}
$$

From Part 1, we know that $v _ { t , i }$ is in the interval $[ L B _ { t , i } , U B _ { t , i } ]$ , where $\boldsymbol { L } \boldsymbol { B } _ { t , i }$ and $U B _ { t , i }$ are the bounds established.

Now, we compare $v _ { t , i } ^ { \prime }$ with these bounds. Since $0 < \beta _ { 2 } < 1$ and we assume $0 < q _ { V } < 1$ , we have $\beta _ { 2 } ( 1 - q _ { V } ) < \beta _ { 2 } < \beta _ { 2 } ( 1 + q _ { V } )$ . This implies a term-by-term inequality, leading to:

$$
L B _ {t, i} <   v _ {t, i} ^ {\prime} <   U B _ {t, i} \tag {A.50}
$$

Consider the function $f ( y ) = 1 / \sqrt { \epsilon + y }$ for $y \geq 0$ . This function is monotonically decreasing and convex. The value $v _ { t , i }$ lies in the interval $[ L \bar { B } _ { t , i } , U B _ { t , i } ]$ , and $v _ { t , i } ^ { \prime }$ is a point within this interval. The maximum absolute difference $| f ( v _ { t , i } ) - f ( v _ { t , i } ^ { \prime } ) |$ must occur when $v _ { t , i }$ is at one of the endpoints of the interval. Therefore, we can bound the difference as:

$$
\left| \frac {1}{\sqrt {\epsilon + v _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right| \leq \max  \left\{\left| \frac {1}{\sqrt {\epsilon + L B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right|, \left| \frac {1}{\sqrt {\epsilon + U B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right| \right\} \tag {A.51}
$$

Since $L B _ { t , i } ~ < ~ v _ { t , i } ^ { \prime } ~ < ~ U B _ { t , i }$ and the function is decreasing, we have $1 / \sqrt { \epsilon + U B _ { t , i } } <$ $1 / \sqrt { \epsilon + v _ { t , i } ^ { \prime } } < 1 / \sqrt { \epsilon + L B _ { t , i } }$ i. We can therefore remove the absolute value signs:

$$
\left| \frac {1}{\sqrt {\epsilon + v _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} \right| \leq \max  \left\{\frac {1}{\sqrt {\epsilon + L B _ {t , i}}} - \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}, \frac {1}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}} - \frac {1}{\sqrt {\epsilon + U B _ {t , i}}} \right\} \tag {A.52}
$$

This completes the proof of the second statement.

![](images/e829b47951584de5eca26eec4f4eb3df53e060b843b3f97dd35197afae6b43f3.jpg)

# A.4 PROOF OF LEMMA A.3

Lemma A.3 (Bound on Discrete Error). Given two discrete-time systems defined for $t \geq 1$ :

• System $\mathrm { A } \colon a _ { t } = k ( a _ { t - 1 } + c _ { t - 1 } ) + d _ { t }$   
• System B: $b _ { t } = k b _ { t - 1 } + d _ { t }$

where the perturbation term $c _ { t }$ is bounded by $| c _ { t } | \leq q | a _ { t } |$ for all t, and the constants $k , q$ satisfy $0 < k < 1$ and $q < k$ .

Under zero initial conditions, where $a _ { 0 } = b _ { 0 } = 0$ , the absolute error between the states of the two systems is bounded by:

$$
\left| a _ {t} - b _ {t} \right| \leq \sum_ {j = 1} ^ {t - 1} \left[ \left(k (1 + q)\right) ^ {t - j} - k ^ {t - j} \right] \left| d _ {j} \right| \tag {A.53}
$$

Proof. First, define the error as $e _ { t } = a _ { t } - b _ { t }$ . Subtracting the two system equations yields the error recurrence relation:

$$
e _ {t} = k e _ {t - 1} + k c _ {t - 1} \tag {A.54}
$$

The explicit solution to this recurrence is $\begin{array} { r } { e _ { t } = k ^ { t } e _ { 0 } + \sum _ { j = 0 } ^ { t - 1 } k ^ { t - j } c _ { j } } \end{array}$ . Under the zero initial condition $a _ { 0 } = b _ { 0 } = 0$ , this simplifies to:

$$
e _ {t} = \sum_ {j = 0} ^ {t - 1} k ^ {t - j} c _ {j} \tag {A.55}
$$

Taking the absolute value and applying the given condition $| c _ { j } | \leq q | a _ { j } |$ , we have:

$$
| e _ {t} | \leq \sum_ {j = 0} ^ {t - 1} k ^ {t - j} | c _ {j} | \leq q \sum_ {j = 0} ^ {t - 1} k ^ {t - j} | a _ {j} | \tag {A.56}
$$

Since $a _ { 0 } = 0$ , the sum starts from $j = 1$ . The state $| a _ { j } |$ can be bounded from its own recurrence $| a _ { t } | \leq k ( 1 + q ) | a _ { t - 1 } | + | d _ { t } |$ , which for $a _ { 0 } = 0$ unrolls to:

$$
| a _ {j} | \leq \sum_ {i = 1} ^ {j} (k (1 + q)) ^ {j - i} | d _ {i} | \tag {A.57}
$$

Substituting the bound for $| a _ { j } |$ into the inequality for $\left| e _ { t } \right|$ gives a double summation:

$$
| e _ {t} | \leq q \sum_ {j = 1} ^ {t - 1} k ^ {t - j} \left(\sum_ {i = 1} ^ {j} (k (1 + q)) ^ {j - i} | d _ {i} |\right) \tag {A.58}
$$

By swapping the order of summation and evaluating the inner geometric series, we obtain the final result:

$$
\left| a _ {t} - b _ {t} \right| \leq \sum_ {j = 1} ^ {t - 1} \left[ \left(k (1 + q)\right) ^ {t - j} - k ^ {t - j} \right] \left| d _ {j} \right| \tag {A.59}
$$

![](images/7867a362e173834fafd63ded3732923479c96eb8860ec8e969b13867bd8bcfb1.jpg)

# A.5 PROOF OF LEMMA A.4

Lemma A.4 (Finite Geometric Series Ratio Bounded by Infinite Sum). Let $( g _ { k } ) _ { k = 0 } ^ { t }$ be a sequence of scalars for any finite $t \in \mathbb N$ . Let the weights be terms of two geometric series, $A _ { k } = a ^ { k }$ and $B _ { k } = b ^ { k }$ , where $a , b \in ( 0 , 1 )$ are the base ratios.

If the condition $a ^ { 2 } < b$ holds, then the ratio of the weighted sum is bounded by a constant derived from the corresponding infinite series:

$$
\frac {\sum_ {k = 0} ^ {t} a ^ {k} \left| g _ {k} \right|}{\sqrt {\sum_ {k = 0} ^ {t} b ^ {k} g _ {k} ^ {2}}} \leq \sqrt {\frac {1}{1 - a ^ {2} / b}} \tag {A.60}
$$

Proof. Let the numerator be $\textstyle N _ { t } = \sum _ { k = 0 } ^ { t } a ^ { k } | g _ { k } |$ and the denominator be $D _ { t } = \sqrt { \sum _ { k = 0 } ^ { t } b ^ { k } g _ { k } ^ { 2 } }$

We rewrite the numerator as:

$$
N _ {t} = \sum_ {k = 0} ^ {t} \left(\frac {a ^ {k}}{\sqrt {b ^ {k}}}\right) \cdot \left(\sqrt {b ^ {k}} | g _ {k} |\right) \tag {A.61}
$$

Applying the Cauchy-Schwarz inequality to these finite sums, we get:

$$
\begin{array}{l} N _ {t} ^ {2} \leq \left(\sum_ {k = 0} ^ {t} \left(\frac {a ^ {k}}{\sqrt {b ^ {k}}}\right) ^ {2}\right) \cdot \left(\sum_ {k = 0} ^ {t} \left(\sqrt {b ^ {k}} \left| g _ {k} \right|\right) ^ {2}\right) \\ = \left(\sum_ {k = 0} ^ {t} \frac {a ^ {2 k}}{b ^ {k}}\right) \cdot \left(\sum_ {k = 0} ^ {t} b ^ {k} g _ {k} ^ {2}\right) \\ = \left(\sum_ {k = 0} ^ {t} \left(\frac {a ^ {2}}{b}\right) ^ {k}\right) \cdot D _ {t} ^ {2} \tag {A.62} \\ \end{array}
$$

The first term is a finite geometric series. Since the condition $a ^ { 2 } < b$ implies that the ratio $r = a ^ { 2 } / b$ is positive and less than 1, all terms in the series are positive. Therefore, the finite sum is always less than or equal to the sum of the infinite series:

$$
\sum_ {k = 0} ^ {t} \left(\frac {a ^ {2}}{b}\right) ^ {k} \leq \sum_ {k = 0} ^ {\infty} \left(\frac {a ^ {2}}{b}\right) ^ {k} = \frac {1}{1 - a ^ {2} / b} \tag {A.63}
$$

Substituting this upper bound back into the inequality for $N _ { t } ^ { 2 }$ , we have:

$$
N _ {t} ^ {2} \leq \left(\frac {1}{1 - a ^ {2} / b}\right) \cdot D _ {t} ^ {2} \tag {A.64}
$$

Taking the square root of both sides gives:

$$
N _ {t} \leq \sqrt {\frac {1}{1 - a ^ {2} / b}} \cdot D _ {t} \tag {A.65}
$$

Finally, dividing by $D _ { t }$ yields the desired result for any finite t:

$$
\frac {N _ {t}}{D _ {t}} = \frac {\sum_ {k = 0} ^ {t} a ^ {k} \left| g _ {k} \right|}{\sqrt {\sum_ {k = 0} ^ {t} b ^ {k} g _ {k} ^ {2}}} \leq \sqrt {\frac {1}{1 - a ^ {2} / b}} \tag {A.66}
$$

![](images/1cbcb7aab97c01e55a5fd671f05390cb8ebbfe6bf545e93fb097c77c2149f9f5.jpg)

# A.6 PROOF OF LEMMA A.5

Lemma A.5 (Bound on the Quantized Momentum Error Ratio). Let $( g _ { k } ) _ { k = 0 } ^ { t }$ be a sequence of scalars. Let the weights be $A _ { k } = \beta _ { 1 } ^ { k } ( ( 1 + q _ { M } ) ^ { k } - 1 )$ and $B _ { k } = ( \beta _ { 2 } ( 1 - q _ { V } ) ) ^ { k }$ . If the condition $\beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } < \beta _ { 2 } ( \bar { 1 } - q _ { V } )$ holds, then the ratio of the weighted sum is bounded by:

$$
\frac {\sum_ {k = 0} ^ {t} A _ {k} \left| g _ {k} \right|}{\sqrt {\sum_ {k = 0} ^ {t} B _ {k} g _ {k} ^ {2}}} \leq q _ {M} \cdot \frac {\sqrt {r ^ {\prime} \left(1 + r ^ {\prime}\right)}}{\left(1 + q _ {M}\right) \left(1 - r ^ {\prime}\right) ^ {3 / 2}}
$$

where r′ = β21 (1+qM )2 . $\begin{array} { r } { r ^ { \prime } = \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } \end{array}$

Proof. Following the proof of Lemma A.4, we apply the Cauchy-Schwarz inequality to get:

$$
\left(\sum_ {k = 0} ^ {t} A _ {k} \left| g _ {k} \right|\right) ^ {2} \leq \left(\sum_ {k = 0} ^ {t} \frac {A _ {k} ^ {2}}{B _ {k}}\right) \cdot \left(\sum_ {k = 0} ^ {t} B _ {k} g _ {k} ^ {2}\right). \tag {A.67}
$$

This implies that the ratio is bounded by the square root of the first term on the right-hand side. We now focus on bounding the term Ptk=  k $\scriptstyle \sum _ { k = 0 } ^ { t } { \frac { A _ { k } ^ { 2 } } { B _ { k } } }$ 0 A2kB . First, we express the ratio $\frac { A _ { k } ^ { 2 } } { B _ { k } }$ as:

$$
\begin{array}{l} \frac {A _ {k} ^ {2}}{B _ {k}} = \frac {(\beta_ {1} ^ {k} ((1 + q _ {M}) ^ {k} - 1)) ^ {2}}{(\beta_ {2} (1 - q _ {V})) ^ {k}} \\ = \left(\frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}\right) ^ {k} ((1 + q _ {M}) ^ {k} - 1) ^ {2}. \tag {A.68} \\ \end{array}
$$

To bound the term $( ( 1 + q _ { M } ) ^ { k } - 1 ) ^ { 2 }$ , we first establish an inequality for $( 1 + q _ { M } ) ^ { k } - 1$ using the Mean Value Theorem. Let $f ( x ) = x ^ { k }$ . For $q _ { M } > 0$ , by the Mean Value Theorem, there exists a $c \in ( 1 , 1 + q _ { M } )$ such that:

$$
\frac {f (1 + q _ {M}) - f (1)}{(1 + q _ {M}) - 1} = f ^ {\prime} (c) \Longrightarrow (1 + q _ {M}) ^ {k} - 1 = q _ {M} \cdot (k c ^ {k - 1}). \tag {A.69}
$$

Since $c < 1 + q _ { M }$ , and for $k \geq 1$ , we have $c ^ { k - 1 } \leq ( 1 + q _ { M } ) ^ { k - 1 }$ . This leads to the inequality:

$$
\left(1 + q _ {M}\right) ^ {k} - 1 \leq k \cdot q _ {M} \cdot \left(1 + q _ {M}\right) ^ {k - 1}. \tag {A.70}
$$

Squaring both sides of (A.70) gives:

$$
\begin{array}{l} ((1 + q _ {M}) ^ {k} - 1) ^ {2} \leq k ^ {2} q _ {M} ^ {2} (1 + q _ {M}) ^ {2 (k - 1)} \\ = \frac {k ^ {2} q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} (1 + q _ {M}) ^ {2 k}. \tag {A.71} \\ \end{array}
$$

Substituting this back into (A.68), and using the definition $\begin{array} { r } { r ^ { \prime } = \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } \end{array}$ , we get:

$$
\begin{array}{l} \frac {A _ {k} ^ {2}}{B _ {k}} \leq \left(\frac {\beta_ {1} ^ {2}}{\beta_ {2} (1 - q _ {V})}\right) ^ {k} \frac {k ^ {2} q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} (1 + q _ {M}) ^ {2 k} \\ = \frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} k ^ {2} \left(\frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}\right) ^ {k} \\ = \frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} k ^ {2} (r ^ {\prime}) ^ {k}. \tag {A.72} \\ \end{array}
$$

Now we sum this term. The conditionderive the closed-form expression for $r ^ { \prime } < 1 \AA$ res for vergence of the infinite series. We first. We start with the geometric series: $\scriptstyle \sum _ { k = 0 } ^ { \infty } k ^ { 2 } x ^ { k }$ $| x | < 1$

$$
\sum_ {k = 0} ^ {\infty} x ^ {k} = \frac {1}{1 - x}. \tag {A.73}
$$

Differentiating with respect to x and multiplying by x gives:

$$
\sum_ {k = 0} ^ {\infty} k x ^ {k} = x \frac {d}{d x} \left(\frac {1}{1 - x}\right) = \frac {x}{(1 - x) ^ {2}}. \tag {A.74}
$$

Differentiating one more time and multiplying by x yields:

$$
\sum_ {k = 0} ^ {\infty} k ^ {2} x ^ {k} = x \frac {d}{d x} \left(\frac {x}{(1 - x) ^ {2}}\right) = x \frac {1 (1 - x) ^ {2} - x (2 (1 - x) (- 1))}{(1 - x) ^ {4}} = \frac {x (1 + x)}{(1 - x) ^ {3}}. \tag {A.75}
$$

$x = r ^ { \prime } .$ $\scriptstyle \sum _ { k = 0 } ^ { t } { \frac { A _ { k } ^ { 2 } } { B _ { k } } }$

$$
\begin{array}{l} \sum_ {k = 0} ^ {t} \frac {A _ {k} ^ {2}}{B _ {k}} \leq \sum_ {k = 0} ^ {\infty} \frac {A _ {k} ^ {2}}{B _ {k}} \\ \leq \sum_ {k = 0} ^ {\infty} \frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} k ^ {2} (r ^ {\prime}) ^ {k} \\ \end{array}
$$

$$
\begin{array}{l} = \frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} \sum_ {k = 0} ^ {\infty} k ^ {2} (r ^ {\prime}) ^ {k} \\ = \frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} \frac {r ^ {\prime} \left(1 + r ^ {\prime}\right)}{\left(1 - r ^ {\prime}\right) ^ {3}}. \tag {A.76} \\ \end{array}
$$

Finally, taking the square root of (A.76) and substituting it back into the result from the Cauchy-Schwarz inequality (A.67) gives the desired bound:

$$
\frac {\sum_ {k = 0} ^ {t} A _ {k} \left| g _ {k} \right|}{\sqrt {\sum_ {k = 0} ^ {t} B _ {k} g _ {k} ^ {2}}} \leq \sqrt {\sum_ {k = 0} ^ {t} \frac {A _ {k} ^ {2}}{B _ {k}}} \leq \sqrt {\frac {q _ {M} ^ {2}}{(1 + q _ {M}) ^ {2}} \frac {r ^ {\prime} \left(1 + r ^ {\prime}\right)}{\left(1 - r ^ {\prime}\right) ^ {3}}} = q _ {M} \cdot \frac {\sqrt {r ^ {\prime} \left(1 + r ^ {\prime}\right)}}{\left(1 + q _ {M}\right) \left(1 - r ^ {\prime}\right) ^ {3 / 2}}. \tag {A.77}
$$

# A.7 PROOF OF LEMMA A.6

Lemma A.6 (Bound on the Quantized Gradient Estimator). Let the stochastic gradient be bounded in infinity norm almost surely by $| | \nabla f _ { t } ( \mathbf { w } ; \gamma ) | | _ { \infty } \leq R - \sqrt { \epsilon }$ for any parameters w. Let the gradient quantization operator satisfy the relative error model $| Q ( z ) - z | \leq q _ { G } | z |$ for any scalar z. The quantized gradient estimator $\widehat { \mathbf { g } _ { t } }$ is defined component-wise for $i \in [ d ]$ as:

$$
\widehat {g} _ {t, i} = \frac {1}{B} \sum_ {j = 1} ^ {B} [ \nabla^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) ] _ {i}, \tag {A.78}
$$

where we use $\nabla ^ { Q } f ( \cdot )$ as shorthand for $Q ( \nabla f ( \cdot ) )$ and [·]i to denote the i-th component. Then, the infinity norm of the estimator is bounded almost surely:

$$
\left\| \widehat {\mathbf {g}} _ {t} \right\| _ {\infty} \leq \left(1 + q _ {G}\right) \left(R - \sqrt {\epsilon}\right). \tag {A.79}
$$

For notational simplicity in subsequent proofs, we will use the slightly looser bound $| | \widehat { \mathbf { g } _ { t } } | | _ { \infty } \leq$ $( 1 + q _ { G } ) R$ .

Proof. We first bound the infinity norm of a single quantized gradient vector $\nabla ^ { Q } f ( \cdot )$ . For any component $i \in [ d ]$ , we have:

$$
\begin{array}{l} \left| \nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) \right| = \left| \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) + \left(\nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) - \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j})\right) \right| \\ \leq \left| \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) \right| + \left| \nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) - \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) \right| \\ \leq \left| \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) \right| + q _ {G} \left| \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) \right| \\ = \left(1 + q _ {G}\right) \left| \nabla_ {i} f \left(\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}\right) \right|. \tag {A.80} \\ \end{array}
$$

Since this holds for any component, it also holds for the component with the maximum absolute value. Therefore, by taking the maximum over $i \in [ d ] ,$ , we can bound the infinity norm:

$$
\begin{array}{l} | | \nabla^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) | | _ {\infty} \leq (1 + q _ {G}) | | \nabla f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) | | _ {\infty} \\ \leq (1 + q _ {G}) (R - \sqrt {\epsilon}). \tag {A.81} \\ \end{array}
$$

Finally, we apply the triangle inequality to the full estimator $\widehat { \mathbf { g } _ { t } }$ , which is the average over B such vectors:

$$
\begin{array}{l} | | \widehat {\mathbf {g}} _ {t} | | _ {\infty} = | | \frac {1}{B} \sum_ {j = 1} ^ {B} \nabla^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) | | _ {\infty} \\ \leq \frac {1}{B} \sum_ {j = 1} ^ {B} | | \nabla^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma_ {t, j}) | | _ {\infty} \\ \leq \frac {1}{B} \sum_ {j = 1} ^ {B} (1 + q _ {G}) (R - \sqrt {\epsilon}) \\ = (1 + q _ {G}) (R - \sqrt {\epsilon}). \tag {A.82} \\ \end{array}
$$

This concludes the proof.

![](images/a786739c48cc3b0fb9f8bc8ef282e5f6cac2bc390926fd493088e748e04c1dfe.jpg)

# A.8 PROOF OF LEMMA A.7

Lemma A.7 (Bound on the Expected Gradient Error with Biased Quantization). Under the assumptions that the infinity norm of stochastic gradient is up bounded (Assumption 4.2), the objective $F$ is L-smooth (Assumption 4.3), and the quantization relative error model holds (Assumption 3.1), the magnitude of the conditional expectation of the total error term $\delta _ { t , i }$ is bounded by:

$$
| \mathbb {E} _ {t - 1} [ \delta_ {t, i} ] | \leq q _ {G} R + L q _ {W} | | \mathbf {w} _ {t - 1} | | _ {2}.
$$

Proof. We start from the decomposition of the conditional expectation of $\delta _ { t , i }$ , which we derived previously:

$$
\begin{array}{l} \mathbb {E} _ {t - 1} \left[ \delta_ {t, i} \right] = \mathbb {E} _ {\gamma} \left[ \nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) - \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) \right] + \mathbb {E} _ {\gamma} \left[ \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) - \nabla_ {i} f (\mathbf {w} _ {t - 1}; \gamma) \right] \\ = \underbrace {\mathbb {E} _ {\gamma} \left[ \nabla_ {i} ^ {Q} f \left(\mathbf {w} _ {t - 1} ^ {Q} ; \gamma\right) - \nabla_ {i} f \left(\mathbf {w} _ {t - 1} ^ {Q} ; \gamma\right) \right]} _ {\text {T e r m I : G r a d i e n t Q u a n t i z a t i o n B i a s}} + \underbrace {\left(\nabla_ {i} F \left(\mathbf {w} _ {t - 1} ^ {Q}\right) - \nabla_ {i} F \left(\mathbf {w} _ {t - 1}\right)\right)} _ {\text {T e r m I I : W e i g h t Q u a n t i z a t i o n B i a s}} \tag {A.83} \\ \end{array}
$$

Using the triangle inequality, we can bound the magnitude as:

$$
| \mathbb {E} _ {t - 1} \left[ \delta_ {t, i} \right] | \leq | \mathrm {T e r m I} | + | \mathrm {T e r m I I} |. \tag {A.84}
$$

We bound each term separately.

Bounding Term I: This term is the expected bias from the (potentially biased) gradient quantization. We first apply Jensen’s inequality for absolute values, i.e., $\lvert \mathbb { E } [ X ] \rvert \leq \mathbf { \dot { \mathbb { E } } } [ \lvert X \rvert ]$ :

$$
\begin{array}{l} | \mathrm {T e r m} \mathbf {I} | = \left| \mathbb {E} _ {\gamma} \left[ \nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) - \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) \right] \right| \\ \leq \mathbb {E} _ {\gamma} \left[ \left| \nabla_ {i} ^ {Q} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) - \nabla_ {i} f (\mathbf {w} _ {t - 1} ^ {Q}; \gamma) \right| \right]. \tag {A.85} \\ \end{array}
$$

By the relative error model for gradient quantization (Assumption 3.1 with factor qG):

$$
| \mathrm {T e r m} \mathbf {I} | \leq \mathbb {E} _ {\gamma} \left[ q _ {G} \left| \nabla_ {i} f \left(\mathbf {w} _ {t - 1} ^ {Q}; \gamma\right) \right| \right] \leq q _ {G} R. \tag {A.86}
$$

Bounding Term II: This term represents the bias from weight quantization. Using the L-smoothness of F (Assumption 4.3) and the relative error for weights (Assumption 3.1):

$$
| \mathrm {T e r m I I} | = | \nabla_ {i} F (\mathbf {w} _ {t - 1} ^ {Q}) - \nabla_ {i} F (\mathbf {w} _ {t - 1}) | \leq | | \nabla F (\mathbf {w} _ {t - 1} ^ {Q}) - \nabla F (\mathbf {w} _ {t - 1}) | | _ {2} \leq L q _ {W} | | \mathbf {w} _ {t - 1} | | _ {2}. \tag {A.87}
$$

Combining the Bounds: Summing the bounds for Term I and Term II, we arrive at the final result:

$$
| \mathbb {E} _ {t - 1} \left[ \delta_ {t, i} \right] | \leq | \mathrm {T e r m I} | + | \mathrm {T e r m I I} | \leq q _ {G} R + L q _ {W} | | \mathbf {w} _ {t - 1} | | _ {2}. \tag {A.88}
$$

![](images/85c08e48518533316374ff0e3eac0fe1058891800da844bcddff38bcafe7d201.jpg)

# A.9 PROOF OF LEMMA A.8 (BOUND ON TERM D)

Lemma A.8 (Bound on Term D). The term D, which captures the error from gradient drift as defined in (A.20), is bounded by:

$$
| D | \leq \frac {\eta_ {t} ^ {2} L ^ {2} \sqrt {1 - \beta_ {1}}}{4 (1 + q _ {G}) R} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) + \frac {(1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}. \tag {A.89}
$$

Proof. We start with the definition of Term D:

$$
D = \sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \left(\mathcal {G} _ {t, i} - \mathcal {G} _ {t - k, i}\right) \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}
$$

To tackle this, we employ the weighted Young’s inequality, which states that for any $\lambda > 0$ ,

$$
x y \leq \frac {\lambda}{2} x ^ {2} + \frac {1}{2 \lambda} y ^ {2} \tag {A.90}
$$

We apply this inequality to each product within the summation for Term D, setting

$$
x = | \mathcal {G} _ {t, i} - \mathcal {G} _ {t - k, i} |, \quad y = \frac {\left| g _ {t - k , i} + \delta_ {t - k , i} \right|}{\sqrt {\epsilon + v _ {t , i} ^ {\prime}}}, \quad \mathrm {a n d} \quad \lambda = \frac {\sqrt {1 - \beta_ {1}}}{2 (1 + q _ {G}) R \sqrt {k + 1}}.
$$

This application gives us an initial bound on the magnitude of D:

$$
| D | \leq \sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \left(\frac {\sqrt {1 - \beta_ {1}}}{4 (1 + q _ {G}) R \sqrt {k + 1}} \left(\mathcal {G} _ {t, i} - \mathcal {G} _ {t - k, i}\right) ^ {2} + \frac {(1 + q _ {G}) R \sqrt {k + 1}}{\sqrt {1 - \beta_ {1}}} \frac {(g _ {t - k , i} + \delta_ {t - k , i}) ^ {2}}{\epsilon + v _ {t , i} ^ {\prime}}\right). \tag {A.91}
$$

To simplify this expression further, we must establish bounds for two of its key components.

First, we can find a lower bound for the denominator term. For any coordinate $i \in [ d ]$ , the recursive definition of $v _ { t , i } ^ { \prime }$ implies that $\epsilon + v _ { t , i } ^ { \prime } \geq \epsilon + \beta _ { 2 } ^ { k } v _ { t - k , i } ^ { \prime } \geq \beta _ { 2 } ^ { k } ( \epsilon + v _ { t - k , i } ^ { \prime } )$ . This allows us to bound the fraction as:

$$
\frac {(g _ {t - k , i} + \delta_ {t - k , i}) ^ {2}}{\epsilon + v _ {t , i} ^ {\prime}} \leq \frac {1}{\beta_ {2} ^ {k}} U _ {t - k, i} ^ {2}. \tag {A.92}
$$

Second, we bound the squared gradient difference using the L-smoothness of the objective function $F .$

$$
\begin{array}{l} | | \mathcal {G} _ {t} - \mathcal {G} _ {t - k} | | _ {2} ^ {2} \leq L ^ {2} | | \mathbf {w} _ {t - 1} - \mathbf {w} _ {t - k - 1} | | _ {2} ^ {2} = L ^ {2} \left\| \sum_ {l = 1} ^ {k} \eta_ {t - l} \mathbf {u} _ {t - l} \right\| _ {2} ^ {2} \\ \leq \eta_ {t} ^ {2} L ^ {2} k \sum_ {l = 1} ^ {k} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2}. \tag {A.93} \\ \end{array}
$$

The final step above follows from Jensen’s inequality and the fact that the step size schedule $\eta _ { t }$ is non-decreasing.

With these two intermediate results, (A.92) and (A.93), we can return to our main inequality (A.91). Substituting these bounds yields:

$$
\begin{array}{l} | D | \leq \left(\sum_ {k = 0} ^ {t - 1} \frac {\eta_ {t} ^ {2} L ^ {2} \sqrt {1 - \beta_ {1}} \beta_ {1} ^ {k}}{4 (1 + q _ {G}) R \sqrt {k + 1}} \left(k \sum_ {l = 1} ^ {k} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2}\right)\right) + \left(\sum_ {k = 0} ^ {t - 1} \frac {(1 + q _ {G}) R \beta_ {1} ^ {k} \sqrt {k + 1}}{\sqrt {1 - \beta_ {1}} \beta_ {2} ^ {k}} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}\right) \\ \leq \frac {\eta_ {t} ^ {2} L ^ {2} \sqrt {1 - \beta_ {1}}}{4 (1 + q _ {G}) R} \left(\sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k} \sum_ {l = 1} ^ {k} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2}\right) + \frac {(1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}. \\ \end{array}
$$

Finally, by rearranging the order of summation in the first term, we arrive at our desired bound:

$$
| D | \leq \frac {\eta_ {t} ^ {2} L ^ {2} \sqrt {1 - \beta_ {1}}}{4 (1 + q _ {G}) R} \left(\sum_ {l = 1} ^ {t - 1} | | \mathbf {u} _ {t - l} | | _ {2} ^ {2} \sum_ {k = l} ^ {t - 1} \beta_ {1} ^ {k} \sqrt {k}\right) + \frac {(1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} | | \mathbf {U} _ {t - k} | | _ {2} ^ {2}. \tag {A.94}
$$

![](images/452d482baced8a3bbd7037c6baefe3d623c67ee4821ff16a5760d3bfb45a1031.jpg)

# A.10 PROOF OF LEMMA A.9 (LOWER BOUND ON TERM C)

Lemma A.9 (Lower Bound on the Expectation of Term C). The expectation of term C, defined in (A.20), is lower-bounded by:

$$
\mathbb {E} \left[ C \right] \geq \frac {1}{2} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right]\right) - \frac {2 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} \mathbb {E} \left[ | | \mathbf {U} _ {t - k} | | _ {2} ^ {2} \right]\right)
$$

$$
- d \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k}. \tag {A.95}
$$

where Mt−k = qGR2+LqW√R||wt−k−1||2 . $\begin{array} { r } { M _ { t - k } = \frac { q _ { G } R ^ { 2 } + L q _ { W } R | | \mathbf { w } _ { t - k - 1 } | | _ { 2 } } { \sqrt { \epsilon } } } \end{array}$ ϵ

Proof. We study the main term of the summation in C, i.e. for $i \in [ d ]$ and $k < t ;$

$$
\mathbb {E} \left[ \mathcal {G} _ {t - k, i} \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i}}} \right] = \mathbb {E} \left[ \nabla_ {i} F (\mathbf {w} _ {t - k - 1}) \frac {\nabla_ {i} f _ {t - k} (\mathbf {w} _ {t - k - 1}) + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i}}} \right]. \tag {A.96}
$$

We will further drop indices in the rest of the proof, noting $\mathcal { G } = \mathcal { G } _ { t - k , i } , g = g _ { t - k , i } , \delta = \delta _ { t - k , i } \widetilde { \boldsymbol { \upsilon } } =$ $\widetilde { v } _ { t , k + 1 , i }$ and $v = v _ { t , i } ^ { \prime }$ . Finally, let us note

$$
s ^ {2} = \sum_ {j = t - k} ^ {t} \beta_ {2} ^ {t - j} (g _ {j, i} + \delta_ {j, i}) ^ {2} \quad \text {a n d} \quad r ^ {2} = \mathbb {E} _ {t - k - 1} \left[ s ^ {2} \right]. \tag {A.97}
$$

In particular we have $\widetilde { v } - v = r ^ { 2 } - s ^ { 2 }$ . With our new notations, we can rewrite (A.96) as

$$
\begin{array}{l} \mathbb {E} \left[ \mathcal {G} \frac {g + \delta}{\sqrt {\epsilon + v}} \right] = \mathbb {E} \left[ \mathcal {G} \frac {g + \delta}{\sqrt {\epsilon + \widetilde {v}}} + \mathcal {G} (g + \delta) \left(\frac {1}{\sqrt {\epsilon + v}} - \frac {1}{\sqrt {\epsilon + \widetilde {v}}}\right) \right] \\ = \mathbb {E} \left[ \mathbb {E} _ {t - k - 1} \left[ \mathcal {G} \frac {g + \delta}{\sqrt {\epsilon + \widetilde {v}}} \right] + \mathcal {G} (g + \delta) \frac {r ^ {2} - s ^ {2}}{\sqrt {\epsilon + v} \sqrt {\epsilon + \widetilde {v}} (\sqrt {\epsilon + v} + \sqrt {\epsilon + \widetilde {v}})} \right] \\ = \mathbb {E} \left[ \frac {\mathcal {G} ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \right] + \mathbb {E} \left[ \frac {\mathcal {G} \mathbb {E} _ {t - k - 1} [ \delta ]}{\sqrt {\epsilon + \widetilde {v}}} \right] + \mathbb {E} \left[ \underbrace {\mathcal {G} (g + \delta) \frac {r ^ {2} - s ^ {2}}{\sqrt {\epsilon + v} \sqrt {\epsilon + \widetilde {v}} (\sqrt {\epsilon + v} + \sqrt {\epsilon + \widetilde {v}})}} _ {E} \right] \\ \geq \mathbb {E} \left[ \frac {\mathcal {G} ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \right] - \frac {q _ {G} R ^ {2} + L q _ {W} R | | \mathbf {w} _ {t - k - 1} | | _ {2}}{\sqrt {\epsilon}} + \mathbb {E} [ E ]. \tag {A.98} \\ \end{array}
$$

The inequality uses Lemma A.7 and the bound for ||∇F (·)||∞. We denote qGR2+LqW√R||wt−k−1||2ϵ ≜ $| | \nabla F ( \cdot ) | | _ { \infty }$ $\begin{array} { r } { \frac { q _ { G } R ^ { 2 } + L q _ { W } R | | \mathbf { w } _ { t - k - 1 } | | _ { 2 } } { \sqrt { \epsilon } } \triangleq } \end{array}$ $M _ { t - k }$ .

Then we focus on $E \colon$

$$
| E | \leq \underbrace {| \mathcal {G} (g + \delta) | \frac {r ^ {2}}{\sqrt {\epsilon + v} (\epsilon + \widetilde {v})}} _ {\kappa} + \underbrace {| \mathcal {G} (g + \delta) | \frac {s ^ {2}}{(\epsilon + v) \sqrt {\epsilon + \widetilde {v}}}} _ {\rho},
$$

due to the fact that $\begin{array} { r } { \sqrt { \epsilon + v } + \sqrt { \epsilon + \widetilde v } \geq \operatorname* { m a x } ( \sqrt { \epsilon + v } , \sqrt { \epsilon + \widetilde v } ) \mathrm { ~ a n d ~ } | r ^ { 2 } - s ^ { 2 } | \leq r ^ { 2 } + s ^ { 2 } } \end{array}$ .

Applying Young’s inequality to κ with

$$
\lambda = \frac {\sqrt {1 - \beta_ {1}} \sqrt {\epsilon + \widetilde {v}}}{2}, x = \frac {| \mathcal {G} |}{\sqrt {\epsilon + \widetilde {v}}}, y = \frac {| g + \delta | r ^ {2}}{\sqrt {\epsilon + \widetilde {v}} \sqrt {\epsilon + v}},
$$

we obtain

$$
\kappa \leq \frac {\mathcal {G} ^ {2}}{4 \sqrt {\epsilon + \widetilde {v}}} + \frac {1}{\sqrt {1 - \beta_ {1}}} \frac {(g + \delta) ^ {2} r ^ {4}}{(\epsilon + \widetilde {v}) ^ {3 / 2} (\epsilon + v)}.
$$

Given that $\epsilon + \widetilde { v } \ge r ^ { 2 }$ and taking the conditional expectation, we can simplify as

$$
\mathbb {E} _ {t - k - 1} \left[ \kappa \right] \leq \frac {\mathcal {G} ^ {2}}{4 \sqrt {\epsilon + \widetilde {v}}} + \frac {1}{\sqrt {1 - \beta_ {1}}} \frac {r ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \mathbb {E} _ {t - k - 1} \left[ \frac {(g + \delta) ^ {2}}{\epsilon + v} \right]. \tag {A.99}
$$

Now turning to $\rho ,$ we use Young’s inequality with

$$
\lambda = \frac {\sqrt {1 - \beta_ {1}} \sqrt {\epsilon + \widetilde {v}}}{2 r ^ {2}}, x = \frac {| \mathcal {G} s |}{\sqrt {\epsilon + \widetilde {v}}}, y = \frac {| s (g + \delta) |}{\epsilon + v},
$$

we obtain

$$
\rho \leq \frac {\mathcal {G} ^ {2}}{4 \sqrt {\epsilon + \widetilde {v}}} \frac {s ^ {2}}{r ^ {2}} + \frac {1}{\sqrt {1 - \beta_ {1}}} \frac {r ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \frac {(g + \delta) ^ {2} s ^ {2}}{(\epsilon + v) ^ {2}}. \tag {A.100}
$$

Given that $\epsilon + v \geq s ^ { 2 }$ , and $\begin{array} { r } { \mathbb { E } _ { t - k - 1 } \left[ \frac { s ^ { 2 } } { r ^ { 2 } } \right] = 1 } \end{array}$ , we obtain after taking the conditional expectation,

$$
\mathbb {E} _ {t - k - 1} \left[ \rho \right] \leq \frac {\mathcal {G} ^ {2}}{4 \sqrt {\epsilon + \widetilde {v}}} + \frac {1}{\sqrt {1 - \beta_ {1}}} \frac {r ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \mathbb {E} _ {t - k - 1} \left[ \frac {(g + \delta) ^ {2}}{\epsilon + v} \right]. \tag {A.101}
$$

Notice that in (A.100), we possibly divide by zero. It suffice to notice that if $r ^ { 2 } = 0$ then $s ^ { 2 } = 0 \mathrm { a } . \mathrm { s }$ . so that $\rho = 0$ and (A.101) is still verified. Summing (A.99) and (A.101), we get

$$
\mathbb {E} _ {t - k - 1} \left[ | E | \right] \leq \frac {\mathcal {G} ^ {2}}{2 \sqrt {\epsilon + \widetilde {v}}} + \frac {2}{\sqrt {1 - \beta_ {1}}} \frac {r ^ {2}}{\sqrt {\epsilon + \widetilde {v}}} \mathbb {E} _ {t - k - 1} \left[ \frac {(g + \delta) ^ {2}}{\epsilon + v} \right]. \tag {A.102}
$$

Given that $r \leq \sqrt { \epsilon + \widetilde { v } }$ by definition of v, and that $r \leq \sqrt { k + 1 } ( 1 + q _ { G } ) R$ , reintroducing the indices we had dropped

$$
\mathbb {E} _ {t - k - 1} \left[ | E | \right] \leq \frac {\mathcal {G} _ {t - k , i} ^ {2}}{2 \sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} + \frac {2 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \sqrt {k + 1} \mathbb {E} _ {t - k - 1} \left[ \frac {(g _ {t - k , i} + \delta_ {t - k , i}) ^ {2}}{\epsilon + v _ {t , i} ^ {\prime}} \right]. \tag {A.103}
$$

Taking the complete expectation and using that by definition $\epsilon + v _ { t , i } ^ { \prime } \geq \epsilon + \beta _ { 2 } ^ { k } v _ { t - k , i } ^ { \prime } \geq \beta _ { 2 } ^ { k } ( \epsilon + v _ { t - k , i } ^ { \prime } )$ we get

$$
\mathbb {E} \left[ | E | \right] \leq \frac {1}{2} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right] + \frac {2 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}} \beta_ {2} ^ {k}} \sqrt {k + 1} \mathbb {E} \left[ \frac {(g _ {t - k , i} + \delta_ {t - k , i}) ^ {2}}{\epsilon + v _ {t - k , i} ^ {\prime}} \right]. \qquad \mathrm {(A . 1 0 4)}
$$

Injecting (A.104) into (A.98) gives us

$$
\begin{array}{l} \sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \mathcal {G} _ {t - k, i} \frac {g _ {t - k , i} + \delta_ {t - k , i}}{\sqrt {\epsilon + v _ {t , i}}} \right] \\ \geq \sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \left(\mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right] - \mathbb {E} \left[ | E | \right] - M _ {t - k}\right) (A.105) \\ \geq \sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \left(\mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k + 1 , i}}} \right] - \left(\frac {1}{2} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \widetilde {v} _ {t , k , i}}} \right] + \frac {2 (1 + q _ {G}) R \sqrt {k + 1}}{\sqrt {1 - \beta_ {1}} \beta_ {2} ^ {k}} \mathbb {E} \left[ \frac {(g _ {t - k , i} + \delta_ {t - k , i}) ^ {2}}{\epsilon + v _ {t - k , i} ^ {\prime}} \right] + M _ {t - k}\right)\right) \\ \geq \frac {1}{2} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ \frac {\mathcal {G} _ {t - k , i} ^ {2}}{\sqrt {\epsilon + \tilde {v} _ {t , k + 1 , i}}} \right]\right) - \frac {2 (1 + q _ {G}) R}{\sqrt {1 - \beta_ {1}}} \left(\sum_ {i \in [ d ]} \sum_ {k = 0} ^ {t - 1} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {k} \sqrt {k + 1} \mathbb {E} \left[ | | \mathbf {U} _ {t - k} | | _ {2} ^ {2} \right]\right) - d \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k}. (A.106) \\ \end{array}
$$

This is the desired lower bound for E [C].

# A.11 PROOF OF LEMMA A.10

Lemma A.10 (Lemma $\mathrm { A } . 2$ in Defossez et al. (2022)) ´ . Assume we have $0 < \beta _ { 1 } < \beta _ { 2 } \leq 1$ and a sequence of real numbers $( a _ { n } ) _ { n \in \mathbb { N } ^ { * } }$ . We define for all $n \in \mathbb { N } ^ { * }$ :

$$
b _ {n} = \sum_ {j = 1} ^ {n} \beta_ {2} ^ {n - j} a _ {j} ^ {2} \quad \mathrm {a n d} \quad c _ {n} = \sum_ {j = 1} ^ {n} \beta_ {1} ^ {n - j} a _ {j}.
$$

Then for any $\epsilon > 0$ , we have the following inequality:

$$
\sum_ {j = 1} ^ {n} \frac {c _ {j} ^ {2}}{\epsilon + b _ {j}} \leq \frac {1}{(1 - \beta_ {1}) (1 - \beta_ {1} / \beta_ {2})} \left(\ln \left(1 + \frac {b _ {n}}{\epsilon}\right) - n \ln (\beta_ {2})\right). \tag {A.107}
$$

Proof. First, we use Jensen’s inequality on $c _ { j } ^ { 2 }$ , noting that $\begin{array} { r } { \sum _ { l = 1 } ^ { j } \beta _ { 1 } ^ { j - l } = \frac { 1 - \beta _ { 1 } ^ { j } } { 1 - \beta _ { 1 } } \le \frac { 1 } { 1 - \beta _ { 1 } } } \end{array}$

$$
c _ {j} ^ {2} = \left(\sum_ {l = 1} ^ {j} \beta_ {1} ^ {j - l} a _ {l}\right) ^ {2} \leq \left(\sum_ {l = 1} ^ {j} \beta_ {1} ^ {j - l}\right) \left(\sum_ {l = 1} ^ {j} \beta_ {1} ^ {j - l} a _ {l} ^ {2}\right) \leq \frac {1}{1 - \beta_ {1}} \sum_ {l = 1} ^ {j} \beta_ {1} ^ {j - l} a _ {l} ^ {2}.
$$

Dividing by $\epsilon + b _ { j }$ and using the fact that for $l \leq j , b _ { j } \geq \beta _ { 2 } ^ { j - l } b _ { l } .$ , which implies $\epsilon + b _ { j } \ge \beta _ { 2 } ^ { j - l } \left( \epsilon + b _ { l } \right)$ , we obtain:

$$
\frac {c _ {j} ^ {2}}{\epsilon + b _ {j}} \leq \frac {1}{1 - \beta_ {1}} \sum_ {l = 1} ^ {j} \beta_ {1} ^ {j - l} \frac {a _ {l} ^ {2}}{\epsilon + b _ {j}} \leq \frac {1}{1 - \beta_ {1}} \sum_ {l = 1} ^ {j} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {j - l} \frac {a _ {l} ^ {2}}{\epsilon + b _ {l}}. \tag {A.108}
$$

Now, we sum over $j \in [ n ]$ and swap the order of summation:

$$
\begin{array}{l} \sum_ {j = 1} ^ {n} \frac {c _ {j} ^ {2}}{\epsilon + b _ {j}} \leq \frac {1}{1 - \beta_ {1}} \sum_ {j = 1} ^ {n} \sum_ {l = 1} ^ {j} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {j - l} \frac {a _ {l} ^ {2}}{\epsilon + b _ {l}} = \frac {1}{1 - \beta_ {1}} \sum_ {l = 1} ^ {n} \frac {a _ {l} ^ {2}}{\epsilon + b _ {l}} \sum_ {j = l} ^ {n} \left(\frac {\beta_ {1}}{\beta_ {2}}\right) ^ {j - l} \\ \leq \frac {1}{(1 - \beta_ {1}) (1 - \beta_ {1} / \beta_ {2})} \sum_ {l = 1} ^ {n} \frac {a _ {l} ^ {2}}{\epsilon + b _ {l}}, \tag {A.109} \\ \end{array}
$$

where the last step uses the sum of a geometric series, since $\beta _ { 1 } / \beta _ { 2 } < 1$ .

The next step is to bound the final sum. Let’s denote $x _ { l } = a _ { l } ^ { 2 }$ . The sum is $\scriptstyle \sum _ { l = 1 } ^ { n } { \frac { x _ { l } } { \epsilon + b _ { l } } }$ xl , where $b _ { l } =$ $\scriptstyle \sum _ { k = 1 } ^ { l } \beta _ { 2 } ^ { l - k } x _ { k }$ . Note that $b _ { l } - x _ { l } = \beta _ { 2 } b _ { l - 1 } ( \mathrm { w i t h } b _ { 0 } = 0 )$ . Using the inequality $\begin{array} { r } { \frac { x } { y } \leq \ln ( y ) - \ln ( y - x ) } \end{array}$ for $0 < x < y$ , we have:

$$
\begin{array}{l} \frac {x _ {l}}{\epsilon + b _ {l}} \leq \ln (\epsilon + b _ {l}) - \ln (\epsilon + b _ {l} - x _ {l}) \\ = \ln (\epsilon + b _ {l}) - \ln (\epsilon + \beta_ {2} b _ {l - 1}) \\ = \ln \left(\frac {\epsilon + b _ {l}}{\epsilon + b _ {l - 1}}\right) + \ln \left(\frac {\epsilon + b _ {l - 1}}{\epsilon + \beta_ {2} b _ {l - 1}}\right). \\ \end{array}
$$

Summing from $l = 1$ to n, the first term forms a telescoping series equal to l $\mathrm { n } ( \epsilon + b _ { n } ) - \mathrm { l n } ( \epsilon ) =$ $\ln ( 1 + b _ { n } / \epsilon )$ . For the second term, since $\beta _ { 2 } \leq 1$ and $b _ { l - 1 } \geq 0 .$ , we have ϵ+β2bl−1 ≥ β2, which $\frac { \epsilon + \beta _ { 2 } b _ { l - 1 } } { \epsilon + b _ { l - 1 } } \ge \beta _ { 2 }$ ϵ+bl−1 implies ln $\begin{array} { r } { \left( \frac { \epsilon + b _ { l - 1 } } { \epsilon + \beta _ { 2 } b _ { l - 1 } } \right) \le - \ln ( \beta _ { 2 } ) } \end{array}$ . Thus, summing over l gives:

$$
\sum_ {l = 1} ^ {n} \frac {a _ {l} ^ {2}}{\epsilon + b _ {l}} \leq \ln \left(1 + \frac {b _ {n}}{\epsilon}\right) - n \ln (\beta_ {2}). \tag {A.110}
$$

This inequality is a useful result in itself, corresponding to the special case where $c _ { j } ^ { 2 }$ is replaced by $a _ { j } ^ { 2 }$ (or equivalently $\beta _ { 1 }  0$ and $a _ { j }$ is replaced by $a _ { j } ^ { 2 } )$ .

Finally, substituting the bound from (A.110) into (A.109) yields the desired result.

# A.12 PROOF OF LEMMA A.11

Lemma A.11 (Lemma A.3 in Defossez et al. (2022)) ´ . For any scalar $\rho \in ( 0 , 1 )$ and any integer $K \in \mathbb N$ , the following bound holds for the finite geometric sum:

$$
\sum_ {k = 0} ^ {K - 1} \rho^ {k} \sqrt {k + 1} \leq \frac {2}{(1 - \rho) ^ {3 / 2}}. \tag {A.111}
$$

Proof. Let the sum be denoted by $\begin{array} { r } { S _ { K } = \sum _ { k = 0 } ^ { K - 1 } \rho ^ { k } \sqrt { k + 1 } } \end{array}$ . We analyze the term $( 1 - \rho ) S _ { K }$

$$
(1 - \rho) S _ {K} = \sum_ {k = 0} ^ {K - 1} \rho^ {k} \sqrt {k + 1} - \sum_ {j = 1} ^ {K} \rho^ {j} \sqrt {j}
$$

$$
= 1 + \sum_ {k = 1} ^ {K - 1} \rho^ {k} (\sqrt {k + 1} - \sqrt {k}) - \rho^ {K} \sqrt {K}.
$$

By the concavity of the square root function, $\begin{array} { r } { \sqrt { k + 1 } - \sqrt { k } \leq \frac { 1 } { 2 \sqrt { k } } } \end{array}$ 1 . This implies:

$$
(1 - \rho) S _ {K} \leq 1 + \sum_ {k = 1} ^ {K - 1} \frac {\rho^ {k}}{2 \sqrt {k}} \leq 1 + \int_ {0} ^ {\infty} \frac {\rho^ {t}}{2 \sqrt {t}} \mathrm {d} t.
$$

The integral is a standard Gaussian integral form which evaluates to $\frac { \sqrt { \pi } } { 2 \sqrt { - \ln ( \rho ) } }$ √ π . Using the inequality $- \ln ( \rho ) \geq 1 - \rho ,$ , we have:

$$
(1 - \rho) S _ {K} \leq 1 + \frac {\sqrt {\pi}}{2 \sqrt {1 - \rho}} \leq \frac {2}{\sqrt {1 - \rho}}.
$$

Dividing by $( 1 - \rho )$ yields the desired result.

![](images/a3677ce765f02fb4f28ca5f36b5e939eae458c4e5692e16f18f2a7c063377fdf.jpg)

# A.13 PROOF OF LEMMA A.12

Lemma A.12 (Lemma A.4 in Defossez et al. (2022)) ´ . For any scalar $\rho \in ( 0 , 1 )$ and any integer $K \in \mathbb N$ , the following bound holds:

$$
\sum_ {k = 0} ^ {K - 1} \rho^ {k} \sqrt {k} (k + 1) \leq \frac {4 \rho}{(1 - \rho) ^ {5 / 2}}. \tag {A.112}
$$

Proof. Let the sum be denoted by $\begin{array} { r } { S _ { K } = \sum _ { k = 0 } ^ { K - 1 } \rho ^ { k } \sqrt { k } ( k + 1 ) } \end{array}$ . We proceed by analyzing $( 1 - \rho ) S _ { K }$

$$
\begin{array}{l} (1 - \rho) S _ {K} = \sum_ {k = 1} ^ {K - 1} \rho^ {k} \left[ \sqrt {k} (k + 1) - k \sqrt {k - 1} \right] - \rho^ {K} k \sqrt {K - 1} \\ \leq \sum_ {k = 1} ^ {K - 1} \rho^ {k} (2 \sqrt {k}), \\ \end{array}
$$

where the inequality holds because $\sqrt { k } ( k + 1 ) - k \sqrt { k - 1 } \leq 2 \sqrt { k } .$ . Re-indexing the sum gives:

$$
(1 - \rho) S _ {K} \leq 2 \rho \sum_ {k = 1} ^ {K - 1} \rho^ {k - 1} \sqrt {k} = 2 \rho \sum_ {j = 0} ^ {K - 2} \rho^ {j} \sqrt {j + 1}.
$$

Applying the result from Lemma A.11 to the final sum, we get:

$$
(1 - \rho) S _ {K} \leq 2 \rho \left(\frac {2}{(1 - \rho) ^ {3 / 2}}\right) = \frac {4 \rho}{(1 - \rho) ^ {3 / 2}}.
$$

Dividing both sides by $( 1 - \rho )$ completes the proof.

![](images/a6b55117300ec78742eca710c5173e3d9b6d339b111cbdc01026e220b8054dcf.jpg)

# A.14 PROOF OF LEMMA A.13

Lemma A.13 (Upper bound of $\begin{array} { r } { \sum _ { t = 1 } ^ { T } \mathbb { E } \left[ \| \mathbf { u } _ { t } \| _ { 2 } ^ { 2 } \right] ) } \end{array}$ . Under the condition that $\beta _ { 1 } ( 1 + q _ { M } ) < \beta _ { 2 } ( 1 -$ $q _ { V } )$ , the expected sum of squared updates over T iterations is bounded by:

$$
\begin{array}{l} \sum_ {t = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right] \leq \frac {d}{\left(1 - \beta_ {1} \left(1 + q _ {M}\right)\right) \left(1 - \frac {\beta_ {1} \left(1 + q _ {M}\right)}{\beta_ {2} \left(1 - q _ {V}\right)}\right)} \\ \times \left(\ln \left(1 + \frac {((1 + q _ {G}) R) ^ {2}}{\epsilon (1 - \beta_ {2} (1 - q _ {V}))}\right) - T \ln (\beta_ {2} (1 - q _ {V}))\right). \tag {A.113} \\ \end{array}
$$

Proof. The proof proceeds by first expanding the term of interest, applying bounds on the moment estimates derived from their recurrence relations, and then leveraging Lemma A.10 to bound the resulting sum.

We begin by expanding the definition of $| | \mathbf { u } _ { t } | | _ { 2 } ^ { 2 }$ , separating the sum over the dimension $d ,$ and taking the expectation:

$$
\sum_ {t = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right] = \sum_ {t = 1} ^ {T} \mathbb {E} \left[ \sum_ {i \in [ d ]} \frac {m _ {t , i} ^ {2}}{\epsilon + v _ {t , i}} \right] = \sum_ {i \in [ d ]} \sum_ {t = 1} ^ {T} \mathbb {E} \left[ \frac {m _ {t , i} ^ {2}}{\epsilon + v _ {t , i}} \right]. \tag {A.114}
$$

For each coordinate $i ,$ we bound the numerator $m _ { t , i } ^ { 2 }$ from above and the denominator $\epsilon + v _ { t , i }$ from below. By unrolling the recurrence for $m _ { t , i }$ and applying the triangle inequality along with the relative error model, we get an upper bound on its magnitude:

$$
| m _ {t, i} | \leq \sum_ {k = 1} ^ {t} \beta_ {1} ^ {t - k} (1 + q _ {M}) ^ {t - k} | \nabla_ {i} f _ {k} (\mathbf {w} _ {k - 1}) + \delta_ {k, i} |. \tag {A.115}
$$

For the denominator, Lemma A.2 provides a lower bound for $v _ { t , i }$ :

$$
v _ {t, i} \geq \sum_ {k = 1} ^ {t} \beta_ {2} ^ {t - k} \left(1 - q _ {V}\right) ^ {t - k} \left(\nabla_ {i} f _ {k} \left(\mathbf {w} _ {k - 1}\right) + \delta_ {k, i}\right) ^ {2}. \tag {A.116}
$$

Substituting these into the sum gives the inequality:

$$
\sum_ {t = 1} ^ {T} \mathbb {E} \left[ | | \mathbf {u} _ {t} | | _ {2} ^ {2} \right] \leq \sum_ {i \in [ d ]} \sum_ {t = 1} ^ {T} \mathbb {E} \left[ \frac {\left(\sum_ {k = 1} ^ {t} \beta_ {1} ^ {t - k} (1 + q _ {M}) ^ {t - k} | \widehat {g} _ {k , i} |\right) ^ {2}}{\epsilon + \sum_ {k = 1} ^ {t} \beta_ {2} ^ {t - k} (1 - q _ {V}) ^ {t - k} \widehat {g} _ {k , i} ^ {2}} \right], \tag {A.117}
$$

where for brevity we denote $\widehat { g } _ { k , i } = \nabla _ { i } f _ { k } ( \mathbf { w } _ { k - 1 } ) + \delta _ { k , i } .$ .

The inner sum over t for each coordinate i in (A.117) perfectly matches the form required by Lemma A.10. To apply it, we make the following substitutions into the lemma’s notation:

• Let the sequence $( a _ { j } ) _ { j \in \mathbb { N } ^ { * } }$ be $a _ { k } = | \widehat { g } _ { k , i } |$ .   
• Let the effective decay factors be $\beta _ { 1 } ^ { \prime } = \beta _ { 1 } ( 1 + q _ { M } )$ and $\beta _ { 2 } ^ { \prime } = \beta _ { 2 } ( 1 - q _ { V } )$ . The lemma’s condition $\beta _ { 1 } ^ { \prime } < \beta _ { 2 } ^ { \prime }$ is satisfied by our assumption.

With these substitutions, the numerator term becomes $\begin{array} { r } { \left( \sum _ { k = 1 } ^ { t } ( \beta _ { 1 } ^ { \prime } ) ^ { t - k } a _ { k } \right) ^ { 2 } = c _ { t } ^ { 2 } } \end{array}$ and the sum in the denominator becomes $\textstyle \sum _ { k = 1 } ^ { t } ( \beta _ { 2 } ^ { \prime } ) ^ { t - k } a _ { k } ^ { 2 } = b _ { t }$ . Applying Lemma A.10 to the sum over t for a fixed i yields:

$$
\sum_ {t = 1} ^ {T} \mathbb {E} \left[ \frac {c _ {t} ^ {2}}{\epsilon + b _ {t}} \right] \leq \frac {1}{(1 - \beta_ {1} ^ {\prime}) (1 - \beta_ {1} ^ {\prime} / \beta_ {2} ^ {\prime})} \left(\ln \left(1 + \frac {b _ {T}}{\epsilon}\right) - T \ln (\beta_ {2} ^ {\prime})\right). \tag {A.118}
$$

The final step is to find an upper bound for $b _ { T } .$ . By definition:

$$
b _ {T} = \sum_ {k = 1} ^ {T} \left(\beta_ {2} ^ {\prime}\right) ^ {T - k} a _ {k} ^ {2} = \sum_ {k = 1} ^ {T} \left(\beta_ {2} \left(1 - q _ {V}\right)\right) ^ {T - k} \widehat {g} _ {k, i} ^ {2}. \tag {A.119}
$$

From Lemma A.6, we have a uniform bound on the quantized gradient estimator, $| \widehat { g } _ { k , i } | \leq ( 1 + q _ { G } ) R .$ Therefore:

$$
\begin{array}{l} b _ {T} \leq \sum_ {k = 1} ^ {T} \left(\beta_ {2} \left(1 - q _ {V}\right)\right) ^ {T - k} \left(\left(1 + q _ {G}\right) R\right) ^ {2} \\ = ((1 + q _ {G}) R) ^ {2} \sum_ {j = 0} ^ {T - 1} (\beta_ {2} (1 - q _ {V})) ^ {j} \\ \end{array}
$$

$$
\leq \left((1 + q _ {G}) R\right) ^ {2} \frac {1}{1 - \beta_ {2} (1 - q _ {V})}. \tag {A.120}
$$

Substituting the bound for $b _ { T }$ back into (A.118), and re-inserting the definitions of $\beta _ { 1 } ^ { \prime }$ and $\beta _ { 2 } ^ { \prime } ,$ we obtain the bound for a single coordinate i. As this bound is identical for all d coordinates, we multiply by d to get the final result stated in (A.113). This completes the proof. □

# A.15 PROOF OF LEMMA A.14 (BOUND ON TERM M)

Lemma A.14 (Bound on Term M). The term M, representing the accumulated quantization bias from (A.26), is bounded by:

$$
M \leq \frac {\eta_ {T} d T}{\sqrt {\epsilon} (1 - \beta_ {1})} \left(q _ {G} R ^ {2} + L q _ {W} R | | \mathbf {w} _ {0} | | _ {2}\right) + \frac {\eta_ {T} ^ {2} d L q _ {W} U R T ^ {2}}{2 \sqrt {\epsilon} (1 - \beta_ {1})}, \tag {A.121}
$$

where $\begin{array} { r } { U = \sqrt { \frac { d } { 1 - \frac { \beta _ { 1 } ^ { 2 } ( 1 + q _ { M } ) ^ { 2 } } { \beta _ { 2 } ( 1 - q _ { V } ) } } } . } \end{array}$

Proof. First, we establish a uniform bound on the update norm $\left| \left| \mathbf { u } _ { t } \right| \right| _ { 2 }$ using Lemma A.4:

$$
\begin{array}{l} | | \mathbf {u} _ {t} | | _ {2} = \sqrt {\sum_ {i \in [ d ]} \frac {m _ {t , i} ^ {2}}{\epsilon + v _ {t , i}}} \\ \leq \sqrt {\sum_ {i \in [ d ]} \frac {(\sum_ {k = 0} ^ {t} \beta_ {1} ^ {t - k} (1 + q _ {M}) ^ {t - k} | \nabla_ {i} f _ {k} (\mathbf {w} _ {k - 1}) + \delta_ {k , i} |) ^ {2}}{(\sum_ {k = 0} ^ {t} \beta_ {2} ^ {t - k} (1 - q _ {V}) ^ {t - k} (\nabla_ {i} f _ {k} (\mathbf {w} _ {k - 1}) + \delta_ {k , i}) ^ {2})}} \\ \leq \sqrt {\frac {d}{1 - \frac {\beta_ {1} ^ {2} (1 + q _ {M}) ^ {2}}{\beta_ {2} (1 - q _ {V})}}} \triangleq U \tag {A.122} \\ \end{array}
$$

Now, let’s recall the definition of $M \colon$ :

$$
M = \eta_ {T} d \sum_ {t = 1} ^ {T} \mathbb {E} \left[ \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} M _ {t - k} \right], \quad \mathrm {w h e r e} \quad M _ {t - k} = \frac {q _ {G} R ^ {2} + L q _ {W} R | | \mathbf {w} _ {t - k - 1} | | _ {2}}{\sqrt {\epsilon}}.
$$

We can split M into two components: a constant part $M _ { \mathrm { c o n s t } }$ and a weight-dependent part $M _ { \mathrm { w e i g h t s } }$

$$
M _ {\mathrm {c o n s t}} = \frac {\eta_ {T} d q _ {G} R ^ {2}}{\sqrt {\epsilon}} \sum_ {t = 1} ^ {T} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k}
$$

$$
M _ {\mathrm {w e i g h t s}} = \frac {\eta_ {T} d L q _ {W} R}{\sqrt {\epsilon}} \sum_ {t = 1} ^ {T} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ | | \mathbf {w} _ {t - k - 1} | | _ {2} \right]
$$

Bounding $M _ { \mathrm { c o n s t } }$ is straightforward. The inner sum is a geometric series bounded by $\frac { 1 } { 1 - \beta _ { 1 } }$ , so the double summation is bounded by T1−β1 . $\frac { T } { 1 - \beta _ { 1 } }$

$$
M _ {\mathrm {c o n s t}} \leq \frac {\eta_ {T} d q _ {G} R ^ {2} T}{\sqrt {\epsilon} (1 - \beta_ {1})}. \tag {A.123}
$$

The main challenge is to bound $M _ { \mathrm { w e i g h t s } }$ . To do this, we first need a bound on the expected weight norm $\mathbb { E } \left[ | | \mathbf { w } _ { j } | | _ { 2 } \right]$ . From the update rule $\mathbf { w } _ { j } = \mathbf { w } _ { j - 1 } - \eta _ { j } \mathbf { u } _ { j }$ , we can unroll the recursion:

$$
\mathbf {w} _ {j} = \mathbf {w} _ {0} - \sum_ {l = 1} ^ {j} \eta_ {l} \mathbf {u} _ {l}.
$$

Applying the triangle inequality and taking the expectation, we get:

$$
\mathbb {E} \left[ | | \mathbf {w} _ {j} | | _ {2} \right] \leq | | \mathbf {w} _ {0} | | _ {2} + \mathbb {E} \left[ \sum_ {l = 1} ^ {j} \eta_ {l} | | \mathbf {u} _ {l} | | _ {2} \right].
$$

Using the uniform bound $| | { \mathbf { u } } _ { l } | | _ { 2 } \leq U$ , we have:

$$
\mathbb {E} \left[ | | \mathbf {w} _ {j} | | _ {2} \right] \leq | | \mathbf {w} _ {0} | | _ {2} + U \sum_ {l = 1} ^ {j} \eta_ {l} \leq | | \mathbf {w} _ {0} | | _ {2} + U j \eta_ {T}.
$$

Now we substitute this bound back into the expression for $M _ { \mathrm { w e i g h t s } }$ . We first swap the order of summation. Let $j = t - k - 1$ . For a fixed $j \in \{ 0 , \ldots , T - 1 \}$ , the term $\mathbb { E } \left[ | | \mathbf { w } _ { j } | | _ { 2 } \right]$ appears when $k = t - j - 1$ . This is valid for t from $j + 1$ to T .

$$
\begin{array}{l} \sum_ {t = 1} ^ {T} \sum_ {k = 0} ^ {t - 1} \beta_ {1} ^ {k} \mathbb {E} \left[ | | \mathbf {w} _ {t - k - 1} | | _ {2} \right] = \sum_ {j = 0} ^ {T - 1} \mathbb {E} \left[ | | \mathbf {w} _ {j} | | _ {2} \right] \sum_ {t = j + 1} ^ {T} \beta_ {1} ^ {t - j - 1} \\ = \sum_ {j = 0} ^ {T - 1} \mathbb {E} \left[ | | \mathbf {w} _ {j} | | _ {2} \right] \sum_ {m = 0} ^ {T - j - 1} \beta_ {1} ^ {m} \\ \leq \frac {1}{1 - \beta_ {1}} \sum_ {j = 0} ^ {T - 1} \mathbb {E} \left[ | | \mathbf {w} _ {j} | | _ {2} \right]. \\ \end{array}
$$

Next, we substitute the linear bound:

$$
\begin{array}{l} \frac {1}{1 - \beta_ {1}} \sum_ {j = 0} ^ {T - 1} \mathbb {E} \left[ \left\| \mathbf {w} _ {j} \right\| _ {2} \right] \leq \frac {1}{1 - \beta_ {1}} \sum_ {j = 0} ^ {T - 1} \left(\left\| \mathbf {w} _ {0} \right\| _ {2} + j \cdot U \cdot \eta_ {T}\right) \\ = \frac {1}{1 - \beta_ {1}} \left(T | | \mathbf {w} _ {0} | | _ {2} + U \eta_ {T} \sum_ {j = 0} ^ {T - 1} j\right). \\ \end{array}
$$

The sum of the first T − 1 integers is (T −1)T2 $T - 1$ $\begin{array} { r } { \frac { ( T - 1 ) T } { 2 } < \frac { T ^ { 2 } } { 2 } } \end{array}$ . This gives: 2

$$
\leq \frac {1}{1 - \beta_ {1}} \left(T | | \mathbf {w} _ {0} | | _ {2} + \frac {T ^ {2}}{2} U \eta_ {T}\right).
$$

Finally, we assemble the complete bound for $M _ { \mathrm { w e i g h t s } } .$ :

$$
M _ {\mathrm {w e i g h t s}} \leq \frac {\eta_ {T} d L q _ {W} R}{\sqrt {\epsilon} (1 - \beta_ {1})} \left(T | | \mathbf {w} _ {0} | | _ {2} + \frac {T ^ {2}}{2} U \eta_ {T}\right).
$$

Combining $M _ { \mathrm { c o n s t } }$ with $M _ { \mathrm { w e i g h t s } }$ , we get the final bound for M.

$$
M \leq \frac {\eta_ {T} d T}{\sqrt {\epsilon} \left(1 - \beta_ {1}\right)} \left(q _ {G} R ^ {2} + L q _ {W} R \left\| \mathbf {w} _ {0} \right\| _ {2}\right) + \frac {\eta_ {T} ^ {2} d L q _ {W} U R T ^ {2}}{2 \sqrt {\epsilon} \left(1 - \beta_ {1}\right)} \tag {A.124}
$$

# B PROOF OF THEOREM 4.6

# B.1 PRELIMINARIES

The momentum of the quantized Muon (Algorithm 1, 3) is defined as

$$
\mathbf {M} _ {t} = \beta \mathbf {M} _ {t - 1} ^ {Q} + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {t} ^ {Q}; \pmb {\xi} _ {t, i}), \quad \mathbf {M} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}). \qquad \mathrm {(B . 1)}
$$

We define the following auxiliary variables for analysis:

$$
\mathbf {C} _ {t} = \beta \mathbf {C} _ {t - 1} + (1 - \beta) \nabla F (\mathbf {W} _ {t}), \quad \mathbf {C} _ {0} = \nabla F (\mathbf {W} _ {0}) \quad \tag {B.2}
$$

$$
\mathbf {X} _ {t} = \beta \mathbf {X} _ {t - 1} + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}), \quad \mathbf {X} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) \quad \quad \mathrm {(B . 3)}
$$

$$
\mathbf {Y} _ {t} = \beta \mathbf {Y} _ {t - 1} + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}), \quad \mathbf {Y} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) \quad \tag {B.4}
$$

$$
\mathbf {Z} _ {t} = \beta \mathbf {Z} _ {t - 1} + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {t} ^ {Q}; \boldsymbol {\xi} _ {t, i}), \quad \mathbf {Z} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0} ^ {Q}; \boldsymbol {\xi} _ {0, i}). \qquad \mathrm {(B . 5)}
$$

We also define the following relative quantization errors $q _ { G } , q _ { W } , q _ { M }$ according to Assumption 3.1 and Lemma B.2, i.e., for any $t \in \{ 0 , 1 , \ldots , T - 1 \}$ and $i \in \{ 1 , 2 , \ldots , B \}$ ,

$$
\begin{array}{l} \| \nabla^ {Q} f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) - \nabla f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) \| _ {F} \leq q _ {G} \| \nabla f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) \| _ {F}, \\ \| \nabla^ {Q} F (\mathbf {W} _ {t}) - \nabla F (\mathbf {W} _ {t}) \| _ {F} \leq q _ {G} \| \nabla F (\mathbf {W} _ {t}) \| _ {F}, \\ \end{array}
$$

$$
\begin{array}{l} \| \nabla^ {Q} f (\mathbf {W} _ {t} ^ {Q}; \boldsymbol {\xi} _ {t, i}) - \nabla f (\mathbf {W} _ {t} ^ {Q}; \boldsymbol {\xi} _ {t, i}) \| _ {F} \leq q _ {G} \| \nabla f (\mathbf {W} _ {t} ^ {Q}; \boldsymbol {\xi} _ {t, i}) \| _ {F}, \\ \| \nabla^ {Q} F (\mathbf {W} _ {t} ^ {Q}) - \nabla F (\mathbf {W} _ {t} ^ {Q}) \| _ {F} \leq q _ {G} \| \nabla F (\mathbf {W} _ {t} ^ {Q}) \| _ {F}, \\ \| \mathbf {W} _ {t} ^ {Q} - \mathbf {W} _ {t} \| _ {F} \leq q _ {W} \| \mathbf {W} _ {t} \| _ {F}, \\ \| \mathbf {M} _ {t} ^ {Q} - \mathbf {M} _ {t} \| _ {F} \leq q _ {M} \| \mathbf {M} _ {t} \| _ {F}. \tag {B.6} \\ \end{array}
$$

# B.2 PROOF OF THEOREM 4.6

Proof. Set $\eta _ { t } = \eta .$ , denote $r = \operatorname* { m i n } \{ m , n \}$ , and according to the L-smoothness of $F ( \cdot )$ , we have

$$
\begin{array}{l} \mathbb {E} [ F (\mathbf {W} _ {t}) - F (\mathbf {W} _ {t + 1}) ] \\ \geq \mathbb {E} [ \langle \nabla F (\mathbf {W} _ {t}), \mathbf {W} _ {t} - \mathbf {W} _ {t + 1} \rangle - \frac {L}{2} \| \mathbf {W} _ {t} - \mathbf {W} _ {t + 1} \| _ {F} ^ {2} ] \\ = \mathbb {E} [ \eta \langle \nabla F (\mathbf {W} _ {t}), \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \rangle - \frac {L}{2} \eta^ {2} \| \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \| _ {F} ^ {2} ] \\ \geq \mathbb {E} [ \eta \langle \nabla F (\mathbf {W} _ {t}), \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \rangle ] - \frac {L}{2} \eta^ {2} r \\ = \mathbb {E} [ \eta \langle \mathbf {M} _ {t}, \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \rangle + \eta \langle \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t}, \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \rangle ] - \frac {L}{2} \eta^ {2} r \\ \geq \mathbb {E} [ \eta \| \mathbf {M} _ {t} \| _ {*} - \eta \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} \cdot \| \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \| _ {F} ] - \frac {L}{2} \eta^ {2} r \\ \geq \mathbb {E} [ \eta \| \nabla F (\mathbf {W} _ {t}) \| _ {*} - \eta \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {*} - \eta \sqrt {r} \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] - \frac {L}{2} \eta^ {2} r \\ \geq \mathbb {E} [ \eta \| \nabla F (\mathbf {W} _ {t}) \| _ {*} - 2 \eta \sqrt {r} \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] - \frac {L}{2} \eta^ {2} r. \tag {B.7} \\ \end{array}
$$

The second inequality is due to $\| \mathbf { U } _ { t } \mathbf { V } _ { t } ^ { \top } \| _ { F } ^ { 2 } = \mathrm { t r } \big ( \mathbf { V } _ { t } \mathbf { U } _ { t } ^ { \top } \mathbf { U } _ { t } \mathbf { V } _ { t } ^ { \top } \big ) \leq r = \mathrm { m i n } \{ m , n \}$ . The third inequality is due to $\mathbf { M } _ { t } = \mathbf { U } _ { t } \mathbf { S } _ { t } \mathbf { V } _ { t } ^ { \top }$ and Cauchy-Schwarz inequality. The last inequality we used the fact that $\| \mathbf { A } \| _ { * } \leq \sqrt { r } \| \mathbf { A } \| _ { F }$ for any $\mathbf { A } \in \mathbb { R } ^ { m \times n }$ .

Summing Eq. (B.7) over $t = 0 , 1 , \dots , T - 1$ , we get

$$
\begin{array}{l} \frac {1}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) \| _ {*} ] \\ \leq \frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{T \eta} + \frac {2 \sqrt {r}}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] + \frac {\eta L r}{2}. \tag {B.8} \\ \end{array}
$$

Next, we focus on term $\mathbb { E } [ \| \nabla F ( \mathbf { W } _ { t } ) - \mathbf { M } _ { t } \| _ { F } ]$ . With auxiliary variables defined in Eq. (B.2)-(B.5), we have

$$
\begin{array}{l} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {C} _ {t} \| _ {F} + \| \mathbf {C} _ {t} - \mathbf {X} _ {t} \| _ {F} + \| \mathbf {X} _ {t} - \mathbf {Y} _ {t} \| _ {F} + \| \mathbf {Y} _ {t} - \mathbf {Z} _ {t} \| _ {F} + \| \mathbf {Z} _ {t} - \mathbf {M} _ {t} \| _ {F} ]. \\ \end{array}
$$

By Lemmas B.3, B.4, B.5, B.6, and B.7, we have

$$
\begin{array}{l} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {C} _ {t} \| _ {F} + \| \mathbf {C} _ {t} - \mathbf {X} _ {t} \| _ {F} + \| \mathbf {X} _ {t} - \mathbf {Y} _ {t} \| _ {F} + \| \mathbf {Y} _ {t} - \mathbf {Z} _ {t} \| _ {F} + \| \mathbf {Z} _ {t} - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \frac {\beta L \eta \sqrt {r}}{1 - \beta} + \beta^ {t} \frac {3 \sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {3 \sigma}{\sqrt {B}} + 3 q _ {G} (\sigma + G) + 3 q _ {G} T \eta \sqrt {r} L + q _ {W} (1 + q _ {G}) D L + \\ q _ {W} (1 + q _ {G}) T \eta \sqrt {r} L + \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} \bigg (\frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + \\ q _ {W} (1 + q _ {G}) D L + (1 + q _ {W}) (1 + q _ {G}) T \eta \sqrt {r} L \Bigg). \\ \end{array}
$$

Summing over $t = 0 , 1 , \dots , T - 1$ , we get

$$
\begin{array}{l} \frac {1}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \frac {\beta L \eta \sqrt {r}}{1 - \beta} + \frac {3 \sigma}{T (1 - \beta) \sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {3 \sigma}{\sqrt {B}} + 3 q _ {G} (\sigma + G) + 3 q _ {G} T \eta \sqrt {r} L + q _ {W} (1 + q _ {G}) D L + \\ q _ {W} (1 + q _ {G}) T \eta \sqrt {r} L + \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} \bigg (\frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + \\ \left. q _ {W} \left(1 + q _ {G}\right) D L + \left(1 + q _ {W}\right) \left(1 + q _ {G}\right) T \eta \sqrt {r} L\right). \tag {B.9} \\ \end{array}
$$

Substitute (B.9) into (B.8), with Assumption 3.1, we have

$$
\begin{array}{l} \frac {1}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) \| _ {*} ] \\ \leq \frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{\eta T} + \frac {L \eta r}{2} + \frac {2 \sqrt {r}}{T} \sum_ {t = 0} ^ {T - 1} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{\eta T} + \frac {L \eta r}{2} + \frac {2 \beta L \eta r}{1 - \beta} + \frac {6 \sigma \sqrt {r}}{T (1 - \beta) \sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {6 \sigma \sqrt {r}}{\sqrt {B}} + \\ 6 q _ {G} \sqrt {r} (\sigma + G) + 6 q _ {G} T \eta r L + 2 q _ {W} (1 + q _ {G}) D L \sqrt {r} + 2 q _ {W} (1 + q _ {G}) T \eta r L + \\ \frac {2 q _ {M} \beta \sqrt {r}}{1 - \beta (1 + q _ {M})} \left(\frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + \right. \\ q _ {W} (1 + q _ {G}) D L + (1 + q _ {W}) (1 + q _ {G}) T \eta \sqrt {r} L \Bigg) \\ \leq \frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{\eta T} + \frac {L \eta r}{2} + \frac {2 \beta L \eta r}{1 - \beta} + \frac {6 \sigma \sqrt {r}}{T (1 - \beta) \sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {6 \sigma \sqrt {r}}{\sqrt {B}} + \\ \Theta \left(q _ {G} + q _ {W} + q _ {G} T \eta + q _ {W} T \eta + \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} \left(1 + \sqrt {1 - \beta} + q _ {G} + q _ {W} + T \eta\right)\right). \\ \end{array}
$$

Let $F ( \mathbf { W } _ { 0 } ) - F ^ { * } \leq \Delta$ , where $\Delta > 0$ is a constant. By setting $B = 1 , 1 - \beta = \Theta ( T ^ { - 1 / 2 } )$ , $\eta = \Theta ( ( 1 - \beta ) ^ { 1 / 2 } T ^ { - 1 / 2 } )$ , we have $T \eta = \Theta ( T ^ { 1 / 4 } )$ . Then we have

$$
\frac {\mathbb {E} [ F (\mathbf {W} _ {0}) - F (\mathbf {W} _ {T}) ]}{\eta T} + \frac {L \eta r}{2} + \frac {2 \beta L \eta r}{1 - \beta} + \frac {6 \sigma \sqrt {r}}{T (1 - \beta) \sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {6 \sigma \sqrt {r}}{\sqrt {B}} = \mathcal {O} (\frac {1}{T ^ {1 / 4}}).
$$

Moreover, with condition $\beta ( 1 + q _ { M } ) < 1$ , suppose $1 - \beta = C _ { \beta } T ^ { - 1 / 2 } , C _ { \beta } > 0$ is a constant. Choose $q _ { M } = C _ { M } T ^ { - 1 / 2 }$ , where $C _ { M } < C _ { \beta } , C _ { M } > 0$ is a constant, then we have

$$
\beta (1 + q _ {M}) = (1 - C _ {\beta} T ^ {- 1 / 2}) (1 + C _ {M} T ^ {- 1 / 2}) = 1 - (C _ {\beta} - C _ {M}) T ^ {- 1 / 2} - C _ {\beta} C _ {M} T ^ {- 1} <   1.
$$

Thus, by setting $q _ { G } = \mathcal { O } ( T ^ { - 1 / 2 } ) , q _ { W } = \mathcal { O } ( T ^ { - 1 / 2 } ) , q _ { M } = \mathcal { O } ( T ^ { - 1 / 2 } )$ , we have

$$
\begin{array}{l} q _ {G} + q _ {W} + q _ {G} T \eta + q _ {W} T \eta + \frac {q _ {M} \beta}{1 - \beta \left(1 + q _ {M}\right)} \left(1 + \sqrt {1 - \beta} + q _ {G} + q _ {W} + T \eta\right) \\ = \mathcal {O} (T ^ {- 1 / 2} + T ^ {- 1 / 2} T ^ {1 / 4} + T ^ {- 1 / 2} (1 + T ^ {- 1 / 4} + T ^ {- 1 / 2} + T ^ {1 / 4})) \\ = \mathcal {O} (T ^ {- 1 / 4}), \\ \end{array}
$$

where we used the fact $\begin{array} { r } { \frac { q _ { M } \beta } { 1 - \beta \left( 1 + q _ { M } \right) } = \mathcal { O } ( q _ { M } \beta ( 1 + \beta ( 1 + q _ { M } ) ) ) = \mathcal { O } ( T ^ { - 1 / 2 } ) } \end{array}$ , and $\beta ( 1 + q _ { M } ) < 1$

Combining the above results, with the fact that $\| \mathbf { A } \| _ { * } \geq \| \mathbf { A } \| _ { F }$ for any matrix A, we complete the proof.

![](images/3521514f884e6941fc4192b6d4a1a6b6a6256e6643ef075bbfe6178d2e24e675.jpg)

# B.3 PROOF OF LEMMA B.1

Lemma B.1 (Bound of $\| \mathbf { W } \| _ { F }$ and $\| \nabla F ( \mathbf { W } ) \| _ { F }$ for Muon). Suppose Assumptions 4.3 and 4.4 hold. The iterates of Muon satisfy that for any $t \geq 0$ ,

$$
\left\| \mathbf {W} _ {t} \right\| _ {F} \leq D + t \eta \sqrt {r}, \quad \left\| \nabla F (\mathbf {W} _ {t}) \right\| _ {F} \leq G + t \eta \sqrt {r} L.
$$

Proof of Lemma B.1. According to the update of Muon, we have

$$
\begin{array}{l} \| \mathbf {W} _ {t} \| _ {F} \\ = \| \mathbf {W} _ {t - 1} - \eta \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \| _ {F} \\ \leq \| \mathbf {W} _ {t - 1} \| _ {F} + \eta \| \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top} \| _ {F} \\ = \| \mathbf {W} _ {t - 1} \| _ {F} + \eta \sqrt {\operatorname {t r} (\mathbf {V} _ {t} \mathbf {U} _ {t} ^ {\top} \mathbf {U} _ {t} \mathbf {V} _ {t} ^ {\top})} \\ \leq \| \mathbf {W} _ {t - 1} \| _ {F} + \eta \sqrt {r} \\ \leq \| \mathbf {W} _ {0} \| _ {F} + t \eta \sqrt {r} \\ \leq D + t \eta \sqrt {r}. \\ \end{array}
$$

The third inequality is because $\mathbf { U } _ { t }$ and $\mathbf { V } _ { t }$ are orthogonal matrices, and the last inequality is due to Assumption 4.4.

$$
\begin{array}{l} \| \nabla F (\mathbf {W} _ {t}) \| _ {F} \\ \leq \| \nabla F (\mathbf {W} _ {0}) \| _ {F} + \sum_ {k = 0} ^ {t - 1} \| \nabla F (\mathbf {W} _ {k + 1}) - \nabla F (\mathbf {W} _ {k}) \| _ {F} \\ \leq G + \sum_ {k = 0} ^ {t - 1} L \left\| \mathbf {W} _ {k + 1} - \mathbf {W} _ {k} \right\| _ {F} \\ \leq G + \sum_ {k = 0} ^ {t - 1} L \eta \sqrt {r} \\ = G + t \eta \sqrt {r} L. \\ \end{array}
$$

The first inequality is due to the triangle inequality, the second inequality is due to Assumption 4.3, and the last inequality is due to the update of Muon. □

# B.4 PROOF OF LEMMA B.2

Lemma B.2. Suppose Assumption 3.1 holds. For any matrix $\mathbf { X } \in \mathbb { R } ^ { m \times n }$ and its quantized version $\mathbf { X } ^ { Q }$ , we have

$$
\| \mathbf {X} ^ {Q} - \mathbf {X} \| _ {F} \leq q \| \mathbf {X} \| _ {F}.
$$

Proof of Lemma B.2. According to Assumption 3.1, we have

$$
\begin{array}{l} \| \mathbf {X} ^ {Q} - \mathbf {X} \| _ {F} ^ {2} = \sum_ {i = 1} ^ {m} \sum_ {j = 1} ^ {n} \left| X _ {i j} ^ {Q} - X _ {i j} \right| ^ {2} \\ \leq \sum_ {i = 1} ^ {m} \sum_ {j = 1} ^ {n} q ^ {2} \left| X _ {i j} \right| ^ {2} \\ = q ^ {2} \| \mathbf {X} \| _ {F} ^ {2}. \\ \end{array}
$$

Taking the square root on both sides, we complete the proof.

![](images/b8878991fe0d68257076caf95a797e8d51ef06c93c3763bf3da2cbde6f1dbe47.jpg)

# B.5 PROOF OF LEMMA B.3

Lemma B.3. Suppose Assumptions 4.3 and 4.4 hold. For any $t \geq 0$ , we have

$$
\mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {C} _ {t} \| _ {F} ] \leq \frac {\beta L \eta \sqrt {r}}{1 - \beta}.
$$

Proof of Lemma B.3. This proof is a standard technique for bounding the bias term of momentum. We have

$$
\begin{array}{l} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - \mathbf {C} _ {t} \| _ {F} ] \\ = \mathbb {E} [ \| \nabla F (\mathbf {W} _ {t}) - (\beta \mathbf {C} _ {t - 1} + (1 - \beta) \nabla F (\mathbf {W} _ {t})) \| _ {F} ] \\ = \mathbb {E} [ \beta \| \nabla F (\mathbf {W} _ {t}) - \mathbf {C} _ {t - 1} \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \nabla F (\mathbf {W} _ {t - 1}) - \mathbf {C} _ {t - 1} \| _ {F} + \beta \| \nabla F (\mathbf {W} _ {t - 1}) - \nabla F (\mathbf {W} _ {t}) \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \nabla F (\mathbf {W} _ {t - 1}) - \mathbf {C} _ {t - 1} \| _ {F} + \beta L \| \mathbf {W} _ {t - 1} - \mathbf {W} _ {t} \| _ {F} ] \\ = \mathbb {E} [ \beta \| \nabla F (\mathbf {W} _ {t - 1}) - \mathbf {C} _ {t - 1} \| _ {F} + \beta L \eta \| \mathbf {U} _ {t - 1} \mathbf {V} _ {t - 1} ^ {\top} \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \nabla F (\mathbf {W} _ {t - 1}) - \mathbf {C} _ {t - 1} \| _ {F} + \beta L \eta \sqrt {r} ] \\ \leq \beta^ {t} \| \nabla F (\mathbf {W} _ {0}) - \mathbf {C} _ {0} \| _ {F} + \sum_ {i = 1} ^ {t} \beta^ {i} L \eta \sqrt {r} \\ \leq \frac {\beta L \eta \sqrt {r}}{1 - \beta}. \\ \end{array}
$$

# B.6 PROOF OF LEMMA B.4

Lemma B.4. Suppose Assumptions 4.1 and 4.2 hold. For any $t \geq 0$ , we have

$$
\mathbb {E} [ \| \mathbf {C} _ {t} - \mathbf {X} _ {t} \| _ {F} ] \leq \beta^ {t} \frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {\sigma}{\sqrt {B}}.
$$

Proof of Lemma B.4. Expanding $\mathbf { C } _ { t }$ and $\mathbf { X } _ { t }$ by their definitions in (B.2) and (B.3), we have

$$
\begin{array}{l} \mathbf {C} _ {t} = \beta^ {t} \mathbf {C} _ {0} + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \nabla F (\mathbf {W} _ {k}), \\ \mathbf {X} _ {t} = \beta^ {t} \mathbf {X} _ {0} + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}). \\ \end{array}
$$

Thus, we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {C} _ {t} - \mathbf {X} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \| \beta^ {t} (\mathbf {C} _ {0} - \mathbf {X} _ {0}) \| _ {F} ] + \mathbb {E} [ (1 - \beta) \| \sum_ {k = 1} ^ {t} \beta^ {t - k} (\nabla F (\mathbf {W} _ {k}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i})) \| _ {F} ] \\ \leq \beta^ {t} \mathbb {E} [ \| \mathbf {C} _ {0} - \mathbf {X} _ {0} \| _ {F} ] + \sqrt {\mathbb {E} [ (1 - \beta) ^ {2} \| \sum_ {k = 1} ^ {t} \beta^ {t - k} (\nabla F (\mathbf {W} _ {k}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ; \boldsymbol {\xi} _ {k , i})) \| _ {F} ^ {2} ]} \\ = \beta^ {t} \mathbb {E} [ \| \mathbf {C} _ {0} - \mathbf {X} _ {0} \| _ {F} ] + \sqrt {\mathbb {E} [ (1 - \beta) ^ {2} \sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {1}{B ^ {2}} \sum_ {i = 1} ^ {B} \| \nabla F (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) - \nabla F (\mathbf {W} _ {k}) \| _ {F} ^ {2} ]} \\ \leq \beta^ {t} \mathbb {E} [ \| \mathbf {C} _ {0} - \mathbf {X} _ {0} \| _ {F} ] + \sqrt {(1 - \beta) ^ {2} \sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {\sigma^ {2}}{B}} \\ \leq \beta^ {t} \frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \frac {\sigma}{\sqrt {B}}. \\ \end{array}
$$

The second inequality is due to Jensen’s inequality, the first equality is due to the independence of $\xi _ { k , i }$ for different k or i, and the third inequality is due to Assumptions 4.1 and 4.2. □

# B.7 PROOF OF LEMMA B.5

Lemma B.5. Suppose Assumptions 4.1, 4.2 and 3.1 hold. For any $t \geq 0 ,$ , we have

$$
\mathbb {E} [ \| \mathbf {X} _ {t} - \mathbf {Y} _ {t} \| _ {F} ] \leq q _ {G} (\sigma + G + t \eta \sqrt {r} L).
$$

Proof of Lemma B.5. By the definition of $\mathbf { X } _ { t }$ and $\mathbf { Y } _ { t }$ in (B.3) and (B.4), we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {X} _ {t} - \mathbf {Y} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \mathbf {X} _ {t - 1} - \mathbf {Y} _ {t - 1} \| _ {F} ] + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) - \nabla^ {Q} f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \mathbf {X} _ {t - 1} - \mathbf {Y} _ {t - 1} \| _ {F} ] + (1 - \beta) \frac {1}{B} \sum_ {i = 1} ^ {B} \mathbb {E} [ q _ {G} \| \nabla f (\mathbf {W} _ {t}; \pmb {\xi} _ {t, i}) \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \mathbf {X} _ {t - 1} - \mathbf {Y} _ {t - 1} \| _ {F} ] + (1 - \beta) \mathbb {E} [ q _ {G} (\sigma + \| \nabla F (\mathbf {W} _ {t}) \| _ {F}) ] \\ \leq \mathbb {E} [ \beta \| \mathbf {X} _ {t - 1} - \mathbf {Y} _ {t - 1} \| _ {F} ] + (1 - \beta) q _ {G} (\sigma + G + t \eta \sqrt {r} L) \\ \leq \beta^ {t} \| \mathbf {X} _ {0} - \mathbf {Y} _ {0} \| _ {F} + (1 - \beta) q _ {G} (\sigma + G + t \eta \sqrt {r} L) \sum_ {k = 0} ^ {t - 1} \beta^ {k} \\ \leq \beta^ {t} q _ {G} (\sigma + G) + (1 - \beta^ {t}) q _ {G} (\sigma + G + t \eta \sqrt {r} L) \\ \leq q _ {G} (\sigma + G) + (1 - \beta^ {t}) q _ {G} t \eta \sqrt {r} L \\ \leq q _ {G} (\sigma + G + t \eta \sqrt {r} L). \\ \end{array}
$$

The second inequality is due to Assumption 3.1, Lemma B.2 and Definition B.6. The third inequality is due to Assumption 4.2. The fourth inequality is due to Lemma B.1. □

# B.8 PROOF OF LEMMA B.6

Lemma B.6. Suppose Assumptions 4.1, 4.2, 4.3 and 3.1 hold. For any $t \geq 0 ,$ , we have

$$
\mathbb {E} [ \| \mathbf {Y} _ {t} - \mathbf {Z} _ {t} \| _ {F} ] \leq \beta^ {t} \cdot \frac {2 \sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {2 \sigma}{\sqrt {B}} + 2 q _ {G} (\sigma + G) + 2 q _ {G} t \eta \sqrt {r} L +
$$

$$
\begin{array}{l} q _ {W} (1 + q _ {G}) D L + q _ {W} (1 + q _ {G}) t \eta \sqrt {r} L, \\ \mathbb {E} [ \| \mathbf {Z} _ {t} \| _ {F} ] \leq \frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + q _ {W} (1 + q _ {G}) D L + \\ (1 + q _ {W}) (1 + q _ {G}) t \eta \sqrt {r} L. \\ \end{array}
$$

Proof of Lemma B.6. By the definition of $\mathbf { Y } _ { t }$ and $\mathbf { Z } _ { t }$ in (B.4) and (B.5), we have

$$
\mathbf {Y} _ {t} = \beta^ {t} \mathbf {Y} _ {0} + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}),
$$

$$
\mathbf {Z} _ {t} = \beta^ {t} \mathbf {Z} _ {0} + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}).
$$

Thus, by the triangle inequality, we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {Y} _ {t} - \mathbf {Z} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \beta^ {t} \| \mathbf {Y} _ {0} - \mathbf {Z} _ {0} \| _ {F} ] + (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}) - \nabla^ {Q} f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i})) \| _ {F} ] \\ \leq \mathbb {E} [ \beta^ {t} \| \mathbf {Y} _ {0} - \mathbf {Z} _ {0} \| _ {F} ] + \underbrace {(1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) - \nabla f (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) \| _ {F} ]} _ {\mathrm {A}} + \\ \underbrace {(1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) - \nabla F (\mathbf {W} _ {k})) \| _ {F} ]} _ {\mathbf {C}} + \\ \underbrace {(1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\nabla F (\mathbf {W} _ {k}) - \nabla F (\mathbf {W} _ {k} ^ {Q})) \| _ {F} ]} _ {\mathrm {H}} + \\ \underbrace {(1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\nabla F (\mathbf {W} _ {k} ^ {Q}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q} ; \pmb {\xi} _ {k , i})) \| _ {F} ]} _ {\mathrm {I}} + \\ \underbrace {(1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q} ; \pmb {\xi} _ {k , i}) - \nabla^ {Q} f (\mathbf {W} _ {k} ^ {Q} ; \pmb {\xi} _ {k , i})) \| _ {F} ]} _ {\mathbf {J}}. \tag {B.10} \\ \end{array}
$$

Next, we bound each term in (B.10) one by one.

Bound on $\beta ^ { t } \mathbb { E } [ \| \mathbf { Y } _ { 0 } - \mathbf { Z } _ { 0 } \| _ { F } ]$ . By the definitions of ${ \bf Y } _ { 0 }$ and $\mathbf { Z } _ { 0 }$ in (B.4) and (B.5), we have

$$
\mathbf {Y} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}),
$$

$$
\mathbf {Z} _ {0} = \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}).
$$

Thus, we have

$$
\beta^ {t} \mathbb {E} [ \| \mathbf {Y} _ {0} - \mathbf {Z} _ {0} \| _ {F} ]
$$

$$
\begin{array}{l} = \beta^ {t} \mathbb {E} [ \| \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}) \| _ {F} ] \\ \leq \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} \mathbb {E} [ \| \nabla^ {Q} f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) - \nabla f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) \| _ {F} ] + \\ \end{array}
$$

$$
\begin{array}{l} \beta^ {t} \mathbb {E} [ \| \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {0}; \boldsymbol {\xi} _ {0, i}) - \nabla F (\mathbf {W} _ {0}) \| _ {F} ] + \\ \beta^ {t} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {0}) - \nabla F (\mathbf {W} _ {0} ^ {Q}) \| _ {F} ] + \\ \beta^ {t} \mathbb {E} [ \| \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla F (\mathbf {W} _ {0} ^ {Q}) - \nabla f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}) \| _ {F} ] + \\ \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}) - \nabla^ {Q} f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}) \| _ {F} ] \\ \leq \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {0}; \pmb {\xi} _ {0, i}) \| _ {F} ] + \beta^ {t} \frac {\sigma}{\sqrt {B}} + \beta^ {t} L q _ {W} \mathbb {E} [ \| \mathbf {W} _ {0} \| _ {F} ] + \beta^ {t} \frac {\sigma}{\sqrt {B}} + \\ \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {0} ^ {Q}; \pmb {\xi} _ {0, i}) \| _ {F} ] \\ \leq \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + G) + \beta^ {t} \frac {2 \sigma}{\sqrt {B}} + \beta^ {t} q _ {W} D L + \beta^ {t} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + q _ {W} D L + G) \\ = \beta^ {t} (2 q _ {G} (\sigma + G) + q _ {W} D L (1 + q _ {G}) + \frac {2 \sigma}{\sqrt {B}}). \tag {B.11} \\ \end{array}
$$

The first inequality is due to the triangle inequality. The second inequality we used Definition B.6 for the first and last terms, Assumption 4.1, 4.2 and Jensen’s inequality for the second and fourth terms, and Assumption 4.3 and Definition B.6 for the third term. The third inequality is due to Assumption 4.2, 4.4 and Definition B.6.

# Bound on A.

$$
\begin{array}{l} A = (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}) - \nabla f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ]) \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + G + t \eta \sqrt {r} L) \\ = (1 - \beta^ {t}) q _ {G} (\sigma + G + t \eta \sqrt {r} L). \tag {B.12} \\ \end{array}
$$

The first inequality is due to Definition B.6 and the triangle inequality. The second inequality is due to Assumption 4.2. The third inequality is due to Lemma B.1.

Bound on C. Similar to Lemma B.4, we have

$$
C = (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k}; \pmb {\xi} _ {k, i}) - \nabla F (\mathbf {W} _ {k})) \| _ {F} ]
$$

$$
\begin{array}{l} \leq (1 - \beta) \sqrt {\mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) - \nabla F (\mathbf {W} _ {k})) \| _ {F} ^ {2} ]} \\ = (1 - \beta) \sqrt {\sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {1}{B ^ {2}} \sum_ {i = 1} ^ {B} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {k} ; \pmb {\xi} _ {k , i}) - \nabla F (\mathbf {W} _ {k}) \| _ {F} ^ {2} ]} \\ \leq (1 - \beta) \sqrt {\sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {1}{B ^ {2}} \sum_ {i = 1} ^ {B} \sigma^ {2}} \\ = (1 - \beta) \sqrt {\frac {1 - \beta^ {2 t}}{1 - \beta^ {2}} \cdot \frac {\sigma^ {2}}{B}} \\ \leq \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}}. \tag {B.13} \\ \end{array}
$$

Bound on H.

$$
\begin{array}{l} H = (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\nabla F (\mathbf {W} _ {k}) - \nabla F (\mathbf {W} _ {k} ^ {Q})) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) - \nabla F (\mathbf {W} _ {k} ^ {Q}) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} L \mathbb {E} [ \| \mathbf {W} _ {k} - \mathbf {W} _ {k} ^ {Q} \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} L q _ {W} \mathbb {E} [ \| \mathbf {W} _ {k} \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} L q _ {W} (D + t \eta \sqrt {r}) \\ \leq (1 - \beta^ {t}) q _ {W} L (D + t \eta \sqrt {r}). \tag {B.14} \\ \end{array}
$$

The first inequality is due to the triangle inequality. The second inequality is due to Assumption 4.3. The third inequality is due to Definition B.6. The fourth inequality is due to Lemma B.1.

Bound on I. Similar to Lemma B.4, we have

$$
\begin{array}{l} I = (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\nabla F (\mathbf {W} _ {k} ^ {Q}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i})) \| _ {F} ] \\ \leq (1 - \beta) \sqrt {\mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\nabla F (\mathbf {W} _ {k} ^ {Q}) - \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q} ; \pmb {\xi} _ {k , i})) \| _ {F} ^ {2} ]} \\ = (1 - \beta) \sqrt {\sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {1}{B ^ {2}} \sum_ {i = 1} ^ {B} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {k} ^ {Q} ; \pmb {\xi} _ {k , i}) - \nabla F (\mathbf {W} _ {k} ^ {Q}) \| _ {F} ^ {2} ]} \\ \leq (1 - \beta) \sqrt {\sum_ {k = 1} ^ {t} \beta^ {2 (t - k)} \frac {1}{B ^ {2}} \sum_ {i = 1} ^ {B} \sigma^ {2}} \\ = (1 - \beta) \sqrt {\frac {1 - \beta^ {2 t}}{1 - \beta^ {2}} \cdot \frac {\sigma^ {2}}{B}} \\ \end{array}
$$

$$
\leq \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}}. \tag {B.15}
$$

Bound on J.

$$
\begin{array}{l} J = (1 - \beta) \mathbb {E} [ \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) - \nabla^ {Q} f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i})) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) \| _ {F} ] \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k} ^ {Q}) \| _ {F} ]) \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + L \mathbb {E} [ \| \mathbf {W} _ {k} ^ {Q} - \mathbf {W} _ {k} \| _ {F} ] + \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ]) \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + L q _ {W} \mathbb {E} [ \| \mathbf {W} _ {k} \| _ {F} ] + \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ]) \\ \leq (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + L q _ {W} (D + t \eta \sqrt {r}) + G + t \eta \sqrt {r} L) \\ \leq (1 - \beta^ {t}) q _ {G} (\sigma + G + q _ {W} D L + (1 + q _ {W}) t \eta \sqrt {r} L). \tag {B.16} \\ \end{array}
$$

The first inequality is due to Definition B.6 and the triangle inequality. The second inequality is due to Assumption 4.2. The third inequality is due to Assumption 4.3 and the triangle inequality. The fourth inequality is due to Definition B.6. The fifth inequality is due to Lemma B.1.

Bound on $\mathbb { E } [ \| \mathbf { Y } _ { t } - \mathbf { Z } _ { t } \| _ { F } ]$ . Substituting (B.11), (B.12), (B.13), (B.14), (B.15) and (B.16) into (B.10), we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {Y} _ {t} - \mathbf {Z} _ {t} \| _ {F} ] \leq \beta^ {t} \cdot \frac {2 \sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {2 \sigma}{\sqrt {B}} + 2 q _ {G} (\sigma + G) + (1 - \beta^ {t}) 2 q _ {G} t \eta \sqrt {r} L + \\ q _ {W} (1 + q _ {G}) D L + (1 - \beta^ {t}) q _ {W} (1 + q _ {G}) t \eta \sqrt {r} L. \\ \leq \beta^ {t} \cdot \frac {2 \sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {2 \sigma}{\sqrt {B}} + 2 q _ {G} (\sigma + G) + 2 q _ {G} t \eta \sqrt {r} L + \\ q _ {W} (1 + q _ {G}) D L + q _ {W} (1 + q _ {G}) t \eta \sqrt {r} L. \\ \end{array}
$$

Bound on $\mathbb { E } [ | \mathbf { Z } _ { t } | | _ { F } ]$ . By the definition of $\mathbf { Z } _ { t }$ in (B.5), we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {Z} _ {t} \| _ {F} ] \\ \leq \mathbb {E} \left[ \beta^ {t} \left\| \mathbf {Z} _ {0} \right\| _ {F} \right] + \mathbb {E} \left[ (1 - \beta) \right\| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot \frac {1}{B} \sum_ {i = 1} ^ {B} \nabla^ {Q} f \left(\mathbf {W} _ {k} ^ {Q}; \boldsymbol {\xi} _ {k, i}\right) \| _ {F} ] \\ \leq \beta^ {t} \mathbb {E} [ \| \mathbf {Z} _ {0} \| _ {F} ] + \mathbb {E} [ (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot \frac {1}{B} \sum_ {i = 1} ^ {B} \| \nabla^ {Q} f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) - \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) \| _ {F} ] + \\ \mathbb {E} [ (1 - \beta) \| \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\frac {1}{B} \sum_ {i = 1} ^ {B} \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) - \nabla F (\mathbf {W} _ {k} ^ {Q})) \| _ {F} ] + \\ \mathbb {E} [ (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \cdot (\| \nabla F (\mathbf {W} _ {k} ^ {Q}) - \nabla F (\mathbf {W} _ {k}) \| _ {F} + \| \nabla F (\mathbf {W} _ {k}) \| _ {F}) ] \\ \end{array}
$$

$$
\begin{array}{l} \leq \beta^ {t} \mathbb {E} [ \| \mathbf {Z} _ {0} \| _ {F} ] + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} \mathbb {E} [ \| \nabla f (\mathbf {W} _ {k} ^ {Q}; \pmb {\xi} _ {k, i}) \| _ {F} ] + \\ \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + (1 - \beta) q _ {W} L \sum_ {k = 1} ^ {t} \beta^ {t - k} \mathbb {E} [ \| \mathbf {W} _ {k} \| _ {F} ] + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ] \\ \leq \beta^ {t} \mathbb {E} [ \| \mathbf {Z} _ {0} \| _ {F} ] + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \frac {1}{B} \sum_ {i = 1} ^ {B} q _ {G} (\sigma + q _ {W} L \mathbb {E} [ \| \mathbf {W} _ {k} \| _ {F} ] + \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ]) + \\ \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + (1 - \beta) q _ {W} L \sum_ {k = 1} ^ {t} \beta^ {t - k} \mathbb {E} [ \| \mathbf {W} _ {k} \| _ {F} ] + (1 - \beta) \sum_ {k = 1} ^ {t} \beta^ {t - k} \mathbb {E} [ \| \nabla F (\mathbf {W} _ {k}) \| _ {F} ] \\ \leq \beta^ {t} \mathbb {E} [ \| \mathbf {Z} _ {0} \| _ {F} ] + (1 - \beta^ {t}) q _ {G} (\sigma + q _ {W} L (D + t \eta \sqrt {r}) + G + t \eta \sqrt {r} L) + \\ \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + (1 - \beta^ {t}) q _ {W} L (D + t \eta \sqrt {r}) + (1 - \beta^ {t}) (G + t \eta \sqrt {r} L) \\ \leq \beta^ {t} (q _ {G} (\sigma + q _ {W} D L + G) + \frac {\sigma}{\sqrt {B}} + q _ {W} D L + G) + \\ (1 - \beta^ {t}) q _ {G} (\sigma + q _ {W} L (D + t \eta \sqrt {r}) + G + t \eta \sqrt {r} L) + \\ \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + (1 - \beta^ {t}) q _ {W} L (D + t \eta \sqrt {r}) + (1 - \beta^ {t}) (G + t \eta \sqrt {r} L) \\ \leq \beta^ {t} \frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + q _ {W} (1 + q _ {G}) D L + \\ (1 - \beta^ {t}) (1 + q _ {W}) (1 + q _ {G}) t \eta \sqrt {r} L \\ \leq \frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + q _ {W} (1 + q _ {G}) D L + (1 + q _ {W}) (1 + q _ {G}) t \eta \sqrt {r} L. \\ \end{array}
$$

The first and second inequalities are due to the triangle inequality. The third inequality we used Definition B.6 for the second term, Jensen’s inequality, Assumptions 4.1, 4.2 for the third term, Assumption 4.3 and Definition B.6 for the fourth term. The fourth inequality we used triangle inequality, Assumptions 4.2, 4.3, Definition B.6. The fifth inequality is due to Lemma B.1.

![](images/c3531c0ea28985c5db09ff8a536719bef21fc41c27a7b8ede538d1d29067e8c7.jpg)

# B.9 PROOF OF LEMMA B.7

Lemma B.7. Suppose Assumptions 4.1, 4.2, 4.3 and 3.1 hold. For any $t \ge 0 , \mathrm { i f } \beta ( 1 + q _ { M } ) < 1$ , we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {Z} _ {t} - \mathbf {M} _ {t} \| _ {F} ] \leq \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} \left(\frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{1 + \beta}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + \right. \\ q _ {W} (1 + q _ {G}) D L + (1 + q _ {W}) (1 + q _ {G}) t \eta \sqrt {r} L \Bigg). \\ \end{array}
$$

Proof of Lemma B.7. By the definitions of $\mathbf { Z } _ { t }$ and $\mathbf { M } _ { t }$ in (B.5) and (B.1), we have

$$
\begin{array}{l} \mathbb {E} [ \| \mathbf {Z} _ {t} - \mathbf {M} _ {t} \| _ {F} ] \\ \leq \mathbb {E} [ \beta \| \mathbf {Z} _ {t - 1} - \mathbf {M} _ {t - 1} ^ {Q} \| _ {F} ] \\ \leq \mathbb {E} \left[ \beta \| \mathbf {Z} _ {t - 1} - \mathbf {M} _ {t - 1} \| _ {F} + \beta \| \mathbf {M} _ {t - 1} - \mathbf {M} _ {t - 1} ^ {Q} \| _ {F} \right] \\ \leq \mathbb {E} [ \beta \| \mathbf {Z} _ {t - 1} - \mathbf {M} _ {t - 1} \| _ {F} + q _ {M} \beta \| \mathbf {M} _ {t - 1} \| _ {F} ] \\ \leq \mathbb {E} [ \beta (1 + q _ {M}) \| \mathbf {Z} _ {t - 1} - \mathbf {M} _ {t - 1} \| _ {F} + q _ {M} \beta \| \mathbf {Z} _ {t - 1} \| _ {F} ] \\ \end{array}
$$

$$
\begin{array}{l} \leq q _ {M} \beta \sum_ {k = 0} ^ {t - 1} \beta^ {k} (1 + q _ {M}) ^ {k} \| \mathbf {Z} _ {t - k - 1} \| _ {F} \\ \leq \frac {q _ {M} \beta}{1 - \beta (1 + q _ {M})} \left(\frac {\sigma}{\sqrt {B}} + \sqrt {\frac {1 - \beta}{(1 + \beta)}} \cdot \frac {\sigma}{\sqrt {B}} + G + q _ {G} (\sigma + G) + \right. \\ \end{array}
$$

$$
\left. q _ {W} \left(1 + q _ {G}\right) D L + \left(1 + q _ {W}\right) \left(1 + q _ {G}\right) t \eta \sqrt {r} L\right). \tag {B.17}
$$

The second inequality is due to the triangle inequality. The third inequality is due to Definition B.6. The fourth inequality is due to the triangle inequality. The fifth inequality is due to $\mathbf { Z } _ { 0 } = \mathbf { M } _ { 0 }$ . The last inequality we used Lemma B.6 □

# C ADDITIONAL EXPERIMENTS AND DETAILS

# C.1 IMITATING QUANTIZATION AND DEQUANTIZATION

We emulate floating-point quantization and dequantization by reducing the mantissa length from its original precision (52 bits for float64 and 23 bits for float32) to M bits, while keeping the exponent and sign bits unchanged. This design choice is motivated by the fact that practical scaling techniques can effectively prevent overflow and underflow (Peng et al., 2023). After truncating the mantissa, we apply stochastic rounding to the nearest two representable values, and then dequantize the result back to standard float32 or float64.

# C.2 SYNTHETIC EXPERIMENTS

We conduct synthetic experiments on the Rosenbrock function, defined as

$$
F (\mathbf {W}) = \sum_ {j = 1} ^ {n - 1} \left(1 0 0 \| \mathbf {W} _ {j + 1} - \mathbf {W} _ {j} ^ {2} \| _ {F} ^ {2} + \| \mathbf {1} _ {m} - \mathbf {W} _ {j} \| _ {F} ^ {2}\right),
$$

where $\mathbf { W } ~ = ~ [ \mathbf { W } _ { 1 } , \mathbf { W } _ { 2 } , \ldots , \mathbf { W } _ { d } ] ~ \in ~ \mathbb { R } ^ { m \times n }$ is the weight matrix. The global minimum is at $\mathbf W ^ { * } ~ = ~ [ \ b 1 _ { m } , \dot { \bf 1 } _ { m } , \dots , \ b 1 _ { m } ]$ with $\mathbf { \bar { \Gamma } } _ { } ( \mathbf { W ^ { * } } ) \mathbf { \Psi } = \mathbf { \Psi } _ { 0 }$ . We set $m \ = \ 5 0 , \ d \ = \ 1 0 0$ , and initialize ${ \bf W } _ { 0 } \sim \dot { \mathcal { N } } ( { \bf 1 } _ { m \times n } , 0 . 1 ^ { 2 } { \bf I } )$ . For Muon, we apply the default hyperparameters in the Newton-Schulz iteration to compute the zeroth power / orthogonalization of G (Jordan et al., 2024), using double precision.

Figure 3 shows the gradient norms of Adam with different quantization errors on the Rosenbrock function. Figure 4 shows the gradient norms of Muon with different quantization errors on the Rosenbrock function.

Figure 5 shows the function values of Adam with different quantization errors on the Rosenbrock function. Figure 6 shows the function values of Muon with different quantization errors on the Rosenbrock function. The relative quantization error is defined as $\frac { | | \mathbf { X } - Q ( \mathbf { \dot { X } } ) | | _ { F } } { | | \mathbf { X } | | _ { F } }$ , measuring the average quantization error of X, where Q(·) is the quantization operator.

Figure 7 shows the effect of quantizing the second moment in Adam to different mantissa lengths M, with all other components kept in FP32. As $\beta _ { 2 } \to 1$ , the optimizer exhibits larger converged gradient norms and becomes more sensitive to quantization errors induced by reduced M. This phenomenon aligns with our theoretical analysis in Theorem 4.5, which highlights the amplification of quantization errors by the inverse square root of historical gradient variances in Adam when $\beta _ { 2 }$ is close to 1.

# C.3 CIFAR-10 EXPERIMENTS

We conduct real-data experiments on the CIFAR-10 dataset (Krizhevsky et al., 2009) using a 4-layer fully connected network (FCN). The architecture is as follows: an input layer with 3072 neurons (corresponding to $3 2 \times 3 2 \times 3$ images), followed by three hidden layers with 512, 256, and 64 neurons, respectively, and an output layer with 10 neurons for classification. ReLU activations are

![](images/4127138f65bcd1b90580e06ac8e990b499134962a93e119c19190faf315bbc17.jpg)

![](images/61fd10486790a821063b3fc1181efa7bceb3be14116eaa584f047f6ddff497e6.jpg)

![](images/d4330e974ab3e5bee0a438711e93f3a966bd7456cb7fb763ced51206d458c191.jpg)

![](images/efa89cd39e2a902a42f211067ad50a3076f8a1c9af7da7f38fa60fe0efaeb311.jpg)

![](images/3b1eecddb6e47aeccd8349e008188909e763e873e3e8e65e3a4cef44a385c3a8.jpg)  
Figure 5: Rosenbrock: Adam relative quantization error of different mantissa bits (M ). Weights error (top left), Gradient error (top right), First moment error (bottom left), Second moment error (bottom right). These results show that the more mantissa bits, the smaller the relative quantization error. Combining with Figure 3, we can see that the more mantissa bits, the smaller quantization error, the better convergence performance (Theorem 4.5).

![](images/77b1f24fa74853bff03aad51218d61881923e6f2d81cda99b49ac4816c5456b8.jpg)

![](images/91f2fd94698e5e1a710d6956ab4ed8f10da48b2eb858bb065555c918b574d90a.jpg)  
Figure 6: Rosenbrock: Muon relative quantization error of different mantissa bits (M ). Weights error (left), Gradient error (middle), Momentum error (right). These results show that the more mantissa bits, the smaller the relative quantization error. Combining with Figure 4, we can see that the more mantissa bits, the smaller quantization error, the better convergence performance (Theorem 4.6).

used for all hidden layers, and the network is trained with the cross-entropy loss for 100 epochs. We evaluate both Adam and Muon under varying quantization precisions.

For Adam, we use mantissa bit-lengths $M \in \{ 1 , 2 , 3 , 7 , 1 0 , 2 3 \}$ , batch size $B = 2 5 6$ , learning rate $\eta = 1 . 5 \times 1 0 ^ { - 4 } , \beta _ { 1 } = 0 . 9 5 , \beta _ { 2 } = 0 . 9 9 9 , \epsilon = 1 0 ^ { - 8 }$ , and weight decay 0.1. For Muon, vector parameters are updated using Adam, while matrix parameters are updated with Muon’s orthogonalization step. We choose mantissa bit-lengths $M \in \{ 2 , 3 , 7 , 1 0 , 2 3 \}$ , batch size $B = 5 1 2$ , learning rate $\eta = 0 . 0 0 1 , \beta = 0 . 9 9$ , weight decay 0.1, and 5 Newton–Schulz iterations, following the iteration hyperparameters in Jordan et al. (2024). The auxiliary Adam optimizer in Muon uses learning rate $\eta = 2 \times 1 0 ^ { - 4 } , \beta _ { 1 } = 0 . 9 , \beta _ { 2 } = 0 . 9 9 9 , \epsilon = 1 0 ^ { - 8 }$ , and weight decay 0.05.

Figure 8 shows the gradient norms of Adam with different quantization errors on CIFAR-10. Figure 9 shows the gradient norms of Muon with different quantization errors on CIFAR-10. Figure 10

shows the quantization errors of Adam with different precision on CIFAR-10. Figure 11 shows the quantization errors of Muon with different precision on CIFAR-10. The relative quantization error is defined as $\frac { \| \mathbf { X } - Q ( \mathbf { X } ) \| _ { F } } { \| \mathbf { X } \| _ { F } }$ , measuring the average quantization error of X, where Q(·) is the quantization operator.

# C.4 NANOGPT EXPERIMENTS

We evaluate the impact of quantization on training the nanoGPT model on the OpenWebText dataset (Gokaslan et al., 2019). The model has ∼ 26.4M parameters, with weight tying between the embedding and the output layer (lm head). Its architecture includes 4 transformer layers, each with 4 attention heads, embedding dimension 384, without dropout, and no bias terms. The dataset contains ∼ 655.4M tokens, and we use a block size (context length) of 512. Training is performed with a batch size of 32 and gradient accumulation of 4, resulting in an effective batch size of 128. Models are trained for up to 10,000 iterations.

Optimizer and Training Settings. We experiment with both AdamW and Muon optimizers, as summarized below:

• AdamW: learning rate $3 \times 1 0 ^ { - 4 }$ , weight decay 0.1, $\beta _ { 1 } = 0 . 9 , \beta _ { 2 } = 0 . 9 5 , { \epsilon } = 1 0 ^ { - 8 }$ , gradient clipping norm 1.0. Learning rate decay is disabled.   
• Muon: 2D parameters in transformer blocks (∼ 7M) are updated with Muon’s orthogonalizationbased step (Newton-Schulz iteration), while all remaining parameters (∼ 19M, including embeddings, layer norms, and output layer) are updated with AdamW. Muon hyperparameters are: learning rate $3 \times 1 0 ^ { - 2 } , \beta = 0 . 9 5$ (with Nesterov momentum), Newton-Schulz steps $5 , \epsilon = 1 \times 1 0 ^ { - 7 }$ for NS iteration. Auxiliary AdamW: learning rate $6 \times 1 0 ^ { - 3 } , \beta _ { 1 } = 0 . 9 , \beta _ { 2 } \stackrel { \cdot } { = } 0 . 9 5 , \epsilon = 1 0 ^ { - 8 }$ , weight decay 0.01, gradient clipping norm 1.0.

Quantization. Following the procedure in Section C, we apply mantissa truncation to weights, gradients, and optimizer states. We vary the mantissa length $M \in \{ 1 , 2 , 1 0 , 2 3 \}$ , keeping exponent and sign bits in full precision.

Results. Figures 12 and 13 show training and validation loss dynamics for nanoGPT under different quantization precisions. We observe that:

• Lower mantissa lengths (e.g., M = 2) induce slightly slower convergence and higher final training loss, consistent with the observed gradient norm amplification in Theorem 4.5 and Theorem 4.6.   
• Muon exhibits greater robustness to low-precision quantization compared to AdamW, achieving lower training and validation loss at $M = 2$ . This aligns with our theoretical findings that Muon’s quantization error amplification is less sensitive than Adam’s.   
• As the mantissa length increases, both AdamW and Muon converge to almost identical training and validation loss, indicating that higher precision mitigates quantization-induced degradation.

Overall, these results on nanoGPT extend the findings from synthetic (Rosenbrock) and CIFAR-10 experiments to a real large-scale language modeling setting, highlighting the interplay between quantization precision, optimizer dynamics, and convergence stability.

![](images/3f37d38d2479633eb63c597d3ef937a58769dbd887a30dead0e66116aeff854d.jpg)

![](images/de891ca0d7d1561a691018f3995c711cbd13fa217a58dc29b28389be2312c7e5.jpg)

![](images/8074be055327111cd55e1cc481573f3eb474c7a6a5e5eb856e106da841b3790d.jpg)  
(a): Mantissa length M = 1.

![](images/e26eac281af292faa2fa48b2181cd713bfbd9ff4c5e3431c980b77e60e130078.jpg)

![](images/dc04592c3bc4b584e4d6732a32763c0d55ef37ce79e485a4b8c9462b2c3ab0ef.jpg)  
(b): Mantissa length $M = 2 .$

![](images/c8025c67d5dc55f9a6b2fbcff14df4600ae1c068cbf3ebaadad5f6f446e2ac88.jpg)

![](images/ed8dced3238f525cf41808851ea252b5db3c198f5f0ea4a287f73cf6e0921b11.jpg)  
(c): Mantissa length M = 4.

![](images/b703b2f5a296c49c5170aca377b2add18c63062518c9b5988dfc37cabd24f299.jpg)

![](images/609c641e2a6b16d98d0d623d1962862d0a3fcf0de23b90d9c51091ce106d3559.jpg)  
(d): Mantissa length $M = 7 .$ .

![](images/f02ca9b09ec420d16d90c939ebb0b695227c71ef1dbca75c653d4cb469c79f94.jpg)  
(e): Mantissa length $M = 1 0 .$ .   
Figure 7: Rosenbrock: Effect of quantizing second moment in Adam to different mantissa lengths M, with all other components kept in FP32. As $\beta _ { 2 }  1$ , the optimizer exhibits larger converged gradient norms and becomes more sensitive to quantization errors induced by reduced M.

![](images/5aa0db71a4a3dfeaf3568ecebd8aa975e061cfa10b5c0928f4123fcc470d35af.jpg)  
Figure 8: CIFAR-10: Adam gradient norms under different mantissa precisions M. Larger mantissa bit-lengths lead to smaller converged gradient norms. Together with Figure 10, this demonstrates that higher precision reduces quantization error and improves convergence, consistent with Theorem 4.5.

![](images/502e4a4a1e8e12ea86bc9e980b6b9afdd7a719b48c764b505fbeabf91c892f9e.jpg)  
Figure 9: CIFAR-10: Muon gradient norms under different mantissa precisions M. Larger mantissa bit-lengths lead to smaller converged gradient norms. Together with Figure 11, this demonstrates that higher precision reduces quantization error and improves convergence, consistent with Theorem 4.6.

![](images/0cd8e52d226731c085c98392d508ddc69c126176166f17fca46e21c386841363.jpg)

![](images/7fa6141c311afaae2153ef7bbcb4fbd39164eea23670aa37f73c063668a1a6e1.jpg)

![](images/ab1f1deb5be1ff98b9315fc70be25bc68ba026e4eda283a99e723a9b63d59474.jpg)

![](images/7bb5b65ff4f385b4bb6f5cf24850ef34428dd48bb3369150e21809f4a5c161d3.jpg)  
Figure 10: CIFAR-10: Adam relative quantization error of different mantissa bits (M ). Weights error (top left), Gradient error (top right), First moment error (bottom left), Second moment error (bottom right). These results show that the more mantissa bits, the smaller the relative quantization error. Combining with Figure 8, we can see that the more mantissa bits, the smaller quantization error, the better convergence performance (Theorem 4.5).

![](images/bfa9f6ccd97259b272d8709b192a555bf30afbb6d966537f0d8696547d2867bc.jpg)

![](images/6bb3c4e344abbcd98f0447b23ce8c24ee89d3eee4a76c7fd2aaa4a11ef75b95d.jpg)

![](images/cf57c0b92a97cfd5ec590bfcf737afc3e4873d28a9ce64e365f99d3fb9ca50cb.jpg)

![](images/22c0036175ed36314f4e52866c634d70ea40f5f5956fad7e2ba2bb71f81223e1.jpg)

![](images/921c0e7359f483e28edeb4652ab6ffd5e87d5712591c582f951c6841ca923f69.jpg)  
Figure 11: CIFAR-10: Muon with auxiliary Adam relative quantization error of different mantissa bits (M ). Weights error (top left), Gradient error (top middle), Momentum error (top right), Auxiliary Adam first moment error (bottom left), Auxiliary Adam second moment error (bottom middle). These results show that the more mantissa bits, the smaller the relative quantization error. Combining with Figure 9, we can see that the more mantissa bits, the smaller quantization error, the better convergence performance (Theorem 4.6).

![](images/3ad64e843806d56536a49ebc577424897d2aed234ed611a6afd62731e523da95.jpg)

![](images/483fd2a73e2fc6e20258611255ec5ae614675cab9a5bc18ad13994ecc36e6662.jpg)  
Figure 12: Training loss of nanoGPT on OpenWebText with varying mantissa lengths M. Lower M slightly increases the training loss due to amplified quantization error.

![](images/e30392ca82c10f26ec4d8b884ca52fc6042fa1a2d767dc70eaee110aef09819d.jpg)

![](images/bb83a4af82484100e8222b68f1c05344ec5c7642cd03c4c5b4ff77e06b37247b.jpg)

![](images/1acd2b043497ff923341755caf5d6db76b4cc6aebc9aebbbf2d02f440a0e525f.jpg)

![](images/e4c86c872d565ab3494f45e46d9b4eb143cef47d51aa6ebc9570518b7d17ce0f.jpg)  
Figure 13: Validation loss of nanoGPT on OpenWebText under varying mantissa precisions M. Higher precision reduces quantization error and improves validation performance, particularly at low M. Notably, Muon exhibits greater robustness to low-precision quantization compared to AdamW, suggesting its potential advantage for low-precision training of large language models.