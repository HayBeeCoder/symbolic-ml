#!/usr/bin/env python3
"""Add extensive XAI analysis section to fresh copy.ipynb with correct math and interpretability."""

import json

XAI_MARKDOWN_1 = r"""## Part 8: Explainable AI (XAI) Analysis

We give a **mathematically precise** and **interpretable** analysis of what the model uses to make predictions.

---

### 8.1 Mathematical setup and notation

**Task (symbolic regression):** Given a dataset of point evaluations
\[
\mathscr{D} = \bigl\{ (x_i,\, y_i) \bigr\}_{i=1}^{N}, \qquad y_i = f(x_i),
\]
where \(f\) is an unknown symbolic expression, the model predicts a **token sequence** \(\hat{\mathbf{t}} = (\hat{t}_1, \ldots, \hat{t}_T)\) that encodes \(\hat{f}\).

**Model structure:**
- **Encoder:** \(\mathbf{h} = \mathrm{Enc}(\mathrm{vec}(\mathscr{D})) \in \mathbb{R}^{d}\), with \(\mathrm{vec}(\mathscr{D}) \in \mathbb{R}^{2N}\) the flattened \([(x_1,y_1),\ldots,(x_N,y_N)]\).
- **Decoder (autoregressive):** At step \(k\), the model outputs logits \(\mathbf{z}_k \in \mathbb{R}^{V}\) (vocabulary size \(V\)) for the next token:
  \[
  \mathbf{z}_k = \mathrm{Dec}\bigl( \mathbf{h},\, \mathrm{Emb}(\hat{t}_1,\ldots,\hat{t}_{k-1}) \bigr), \qquad
  p(t_k \mid t_{1:k-1}, \mathscr{D}) = \mathrm{softmax}(\mathbf{z}_k).
  \]

**Goals of XAI here:**
1. **Input attribution:** Which observations \((x_i, y_i)\) most influence the prediction?
2. **Sensitivity:** How does the prediction change when we perturb or remove one data point?
3. **Token-level uncertainty:** How confident is the model at each decoding step?
"""

XAI_MARKDOWN_2 = r"""### 8.2 Input gradient attribution

**Definition:** For a chosen loss \(L\) (e.g. cross-entropy for the first predicted token), the **attribution** of the \(i\)-th data point is the magnitude of the gradient of \(L\) with respect to that input:
\[
\alpha_i = \left\| \frac{\partial L}{\partial \mathscr{D}_i} \right\|_2
= \sqrt{ \left( \frac{\partial L}{\partial x_i} \right)^2 + \left( \frac{\partial L}{\partial y_i} \right)^2 },
\]
where \(\mathscr{D}_i = (x_i, y_i)\). Large \(\alpha_i\) means the model's prediction is **sensitive** to that point—it is an important "evidence" for the prediction.

**Interpretation:** Points with high \(\alpha_i\) are those the model effectively "attends to" when predicting the expression.
"""

XAI_MARKDOWN_3 = r"""### 8.3 Sensitivity (leave-one-out) analysis

**Definition:** For each index \(i \in \{1,\ldots,N\}\), define the **masked dataset**
\[
\mathscr{D}_{-i} = \bigl\{ (x_j, y_j) : j \neq i \bigr\} \cup \bigl\{ (x_i, \bar{y}) \bigr\},
\]
where \(\bar{y}\) is a neutral value (e.g. 0 or the mean of \(y\)). We compare the prediction on \(\mathscr{D}\) vs \(\mathscr{D}_{-i}\):
\[
\Delta_i = \mathbb{1}\bigl[ \hat{f}(\mathscr{D}) \neq \hat{f}(\mathscr{D}_{-i}) \bigr] \quad \text{(flip indicator)}, \quad
\text{or} \quad s_i = 1 - \frac{ \langle \mathbf{p}(\mathscr{D}), \mathbf{p}(\mathscr{D}_{-i}) \rangle }{ \|\mathbf{p}(\mathscr{D})\| \|\mathbf{p}(\mathscr{D}_{-i})\| } \quad \text{(probability change)}.
\]
**Interpretation:** If \(\Delta_i = 1\) or \(s_i\) is large, the \(i\)-th point is **critical**: removing or masking it changes the model's decision.
"""

XAI_MARKDOWN_4 = r"""### 8.4 Token-level confidence and entropy

At each decoding step \(t\), the model outputs a distribution over tokens: \(p_t = \mathrm{softmax}(\mathbf{z}_t)\). We measure **uncertainty** by the **entropy**:
\[
H_t = -\sum_{k=1}^{V} p_{t,k} \log p_{t,k}.
\]
- **High \(H_t\):** model is uncertain (spread-out distribution).
- **Low \(H_t\):** model is confident (peak on one token).

**Confidence** can be taken as the maximum probability: \(\max_k p_{t,k}\). We plot both along the sequence to see where the model is sure vs hesitant.
"""

XAI_MARKDOWN_5 = r"""### 8.5 Integrated Gradients (optional)

**Definition:** Integrated Gradients attributes importance by integrating the gradient from a **reference input** \(\mathscr{D}^{\mathrm{ref}}\) to the actual input \(\mathscr{D}\):
\[
\mathrm{IG}_i(\mathscr{D}) = (\mathscr{D}_i - \mathscr{D}_i^{\mathrm{ref}}) \cdot \int_0^1 \frac{\partial F}{\partial \mathscr{D}_i}\Bigl( \mathscr{D}^{\mathrm{ref}} + \alpha (\mathscr{D} - \mathscr{D}^{\mathrm{ref}}) \Bigr) \, d\alpha,
\]
where \(F\) is the scalar function we explain (e.g. log-probability of the predicted token). In practice we approximate the integral by a Riemann sum with \(m\) steps. **Interpretation:** \(\mathrm{IG}_i\) assigns a signed importance to each input dimension; \(|\mathrm{IG}_i|\) large means that dimension strongly influenced the output.
"""

XAI_MARKDOWN_6 = r"""### 8.6 Summary and validity

| Method | What it tells you | Limitation |
|--------|-------------------|------------|
| **Gradient attribution** \(\alpha_i\) | Which \((x_i,y_i)\) the prediction is locally sensitive to | Depends on the chosen loss/token; local linear view |
| **Leave-one-out** \(\Delta_i\) | Whether point \(i\) is critical for the **discrete** prediction | Binary; masking strategy matters |
| **Entropy \(H_t\)** | Where the model is uncertain along the sequence | Per-step only, not global |
| **Integrated Gradients** | Signed, path-based attribution w.r.t. a reference | Choice of reference affects result |

Together these give a **valid** and **interpretable** picture: which data points matter, how robust the prediction is to removing a point, and where the model is confident vs uncertain.
"""

XAI_CODE_1 = r'''# --- 8.2 Input gradient attribution ---
def input_gradient_attribution(model, data, vec_true, criterion, device="cpu", use_first_token=True):
    """
    Compute attribution α_i = ||∂L/∂D_i||_2 for each data point (x_i, y_i).
    L is cross-entropy for the first predicted token (or a chosen step).
    """
    model.to(device)
    model.eval()
    data = data.unsqueeze(0).to(device).clone().requires_grad_(True)
    pad_id = forward_token_map["<PAD>"]
    x_in = torch.full((1, model.T - 1), pad_id, dtype=torch.long, device=device)
    logits = model(data, x_in)
    target = vec_true[0:1].to(device)
    loss = criterion(logits, target)
    loss.backward()
    grad = data.grad[0].detach().cpu().numpy()  # (N, 2)
    alpha = np.linalg.norm(grad, axis=1)  # (N,)
    return alpha, grad

def plot_input_attribution(data, alpha, title=None):
    """Plot (x_i, y_i) with point size/color proportional to attribution α_i."""
    data = data.squeeze().cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    data = np.atleast_2d(data)
    if data.shape[0] == 1:
        data = data.reshape(-1, 2)
    n_pts = data.shape[0]
    if alpha is None:
        return
    alpha = np.asarray(alpha).flatten()
    alpha = alpha[:n_pts] if len(alpha) >= n_pts else np.pad(alpha, (0, n_pts - len(alpha)), constant_values=0)
    alpha_n = alpha / (alpha.max() + 1e-8)
    sizes = np.asarray(20 + 80 * alpha_n, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(data[:, 0], data[:, 1], c=alpha_n, s=sizes, cmap="hot", alpha=0.85)
    plt.colorbar(sc, label=r"Attribution $\alpha_i$ (normalized)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$f(x)$")
    ax.set_title(title or r"Input attribution: $\alpha_i = \|\partial L / \partial \mathscr{D}_i\|_2$")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example: one test sample
idx = 0
data_sample, vec_true = test_dataset[idx]
data_sample = data_sample.unsqueeze(0)
criterion = nn.CrossEntropyLoss()
alpha, grad = input_gradient_attribution(model, data_sample, vec_true, criterion)
plot_input_attribution(data_sample, alpha)
'''

XAI_CODE_2 = r'''# --- 8.3 Leave-one-out sensitivity ---
def leave_one_out_sensitivity(model, data, mask_value=0.0, device="cpu"):
    """
    For each i, mask the i-th point to (x_i, mask_value) and check if prediction changes.
    Returns: pred_original, pred_masked_list, flip_indicator (length N).
    """
    model.to(device)
    model.eval()
    data = data.unsqueeze(0).to(device)
    with torch.no_grad():
        pred_original = model.inference(data)
    N = data.shape[1]
    pred_masked_list = []
    for i in range(N):
        data_masked = data.clone()
        data_masked[0, i, 1] = mask_value
        with torch.no_grad():
            pred_m = model.inference(data_masked)
        pred_masked_list.append(pred_m)
    flips = []
    for i in range(N):
        flips.append(not torch.equal(pred_original, pred_masked_list[i]))
    return pred_original, pred_masked_list, np.array(flips)

def plot_leave_one_out(data, flip_indicator, title=None):
    """Scatter (x_i, y_i) with color = whether prediction flips when point is masked."""
    data = data.squeeze().cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(data[:, 0], data[:, 1], c=flip_indicator, cmap="RdYlGn_r", s=50, alpha=0.8)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$f(x)$")
    ax.set_title(title or "Leave-one-out: red = prediction flips when point masked")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example
data_sample, _ = test_dataset[idx]
pred_orig, pred_masked_list, flips = leave_one_out_sensitivity(model, data_sample)
print(f"Fraction of points that flip prediction when masked: {flips.mean():.2%}")
plot_leave_one_out(data_sample, flips)
'''

XAI_CODE_3 = r'''# --- 8.4 Token-level entropy and confidence ---
def prediction_entropy_and_confidence(model, data, device="cpu", max_steps=None):
    """
    Run autoregressive prediction and at each step t record:
    - entropy H_t = -sum_k p_{t,k} log p_{t,k}
    - confidence = max_k p_{t,k}
    """
    model.to(device)
    model.eval()
    data = data.unsqueeze(0).to(device)
    T = model.T
    steps = min(max_steps or T, T)
    pad_id = forward_token_map["<PAD>"]
    x = torch.full((1, T), pad_id, dtype=torch.long, device=device)
    entropies = []
    confidences = []
    with torch.no_grad():
        for t in range(steps):
            input_seq = torch.full((1, T - 1), pad_id, dtype=torch.long, device=device)
            if t > 0:
                input_seq[:, -t:] = x[:, :t]
            logits = model(data, input_seq)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            p = probs + 1e-10
            H_t = -np.sum(p * np.log(p))
            entropies.append(H_t)
            confidences.append(np.max(probs))
            next_token = torch.argmax(logits, dim=1)
            x[:, t] = next_token
    return np.array(entropies), np.array(confidences)

def plot_entropy_confidence(entropies, confidences, tokens_pred=None):
    """Plot H_t and max prob over decoding steps."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    steps = np.arange(len(entropies))
    ax1.bar(steps, entropies, color="steelblue", alpha=0.8)
    ax1.set_ylabel(r"Entropy $H_t$")
    ax1.set_title(r"Token-level uncertainty: $H_t = -\sum_k p_{t,k} \log p_{t,k}$")
    ax1.grid(True, alpha=0.3, axis="y")
    ax2.bar(steps, confidences, color="coral", alpha=0.8)
    ax2.set_ylabel(r"Confidence $\max_k p_{t,k}$")
    ax2.set_xlabel("Decoding step $t$")
    ax2.set_title("Token-level confidence")
    ax2.grid(True, alpha=0.3, axis="y")
    if tokens_pred is not None and len(tokens_pred) <= len(steps):
        ax2.set_xticks(steps[: len(tokens_pred)])
        ax2.set_xticklabels(tokens_pred, rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

# Example
entropies, confidences = prediction_entropy_and_confidence(model, data_sample)
pred_seq = model.inference(data_sample.unsqueeze(0))[0]
tokens_pred = [str(backward_token_map.get(int(pred_seq[t].item()), "?")) for t in range(len(entropies))]
plot_entropy_confidence(entropies, confidences, tokens_pred)
'''

XAI_CODE_4 = r'''# --- 8.5 Integrated Gradients (approximation) ---
def integrated_gradients(model, data, vec_true, criterion, device="cpu", m=20, ref="zeros"):
    """
    Approximate IG_i = (D_i - D_i_ref) * int_0^1 (∂F/∂D_i)(D_ref + α(D - D_ref)) dα
    using Riemann sum with m steps. ref can be "zeros" or "mean".
    """
    model.to(device)
    model.eval()
    data = data.unsqueeze(0).to(device)
    if ref == "zeros":
        data_ref = torch.zeros_like(data, device=device)
    else:
        data_ref = data.mean(dim=1, keepdim=True).expand_as(data).clone()
    data_ref = data_ref.clone().requires_grad_(False)
    alphas = np.linspace(0, 1, m + 1)
    ig = np.zeros((data.shape[1], data.shape[2]))
    pad_id = forward_token_map["<PAD>"]
    x_in = torch.full((1, model.T - 1), pad_id, dtype=torch.long, device=device)
    target = vec_true[0:1].to(device)
    for alpha in alphas[1:]:
        data_alpha = (data_ref + alpha * (data - data_ref)).clone().requires_grad_(True)
        logits = model(data_alpha, x_in)
        loss = criterion(logits, target)
        loss.backward()
        ig += data_alpha.grad[0].detach().cpu().numpy()
    ig = (data[0].detach().cpu().numpy() - data_ref[0].detach().cpu().numpy()) * (ig / m)
    return ig

def plot_integrated_gradients(data, ig, title=None):
    """Plot |IG| per data point (L2 over the 2 dimensions per point)."""
    data = data.squeeze().cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
    ig_norm = np.linalg.norm(ig, axis=1)
    ig_norm = ig_norm / (ig_norm.max() + 1e-8)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(data[:, 0], data[:, 1], c=ig_norm, s=20 + 80 * ig_norm, cmap="coolwarm", alpha=0.85)
    plt.colorbar(sc, label=r"$|\mathrm{IG}_i|$ (normalized)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$f(x)$")
    ax.set_title(title or "Integrated Gradients attribution")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example (fewer steps for speed)
ig = integrated_gradients(model, data_sample, vec_true, criterion, m=15)
plot_integrated_gradients(data_sample, ig)
'''

XAI_CODE_5 = r'''# --- 8.6 Display expressions for the explained example ---
def show_target_vs_predicted(data_sample, vec_true, pred_original):
    """Show target and predicted expressions in mathematical form."""
    seq_true = [backward_token_map.get(int(vec_true[t].item()), "?") for t in range(vec_true.shape[0])]
    if "<EOS>" in seq_true:
        seq_true = seq_true[: seq_true.index("<EOS>")]
    seq_pred = [backward_token_map.get(int(pred_original[0, t].item()), "?") for t in range(pred_original.shape[1])]
    if "<EOS>" in seq_pred:
        seq_pred = seq_pred[: seq_pred.index("<EOS>")]
    try:
        root_t = prefix_sequence_to_tree(seq_true, binary_operators, unary_operators, leaves)
        expr_t = tree_to_sympy(root_t, binary_operators, unary_operators, leaves)
    except Exception:
        expr_t = None
    try:
        root_p = prefix_sequence_to_tree(seq_pred, binary_operators, unary_operators, leaves)
        expr_p = tree_to_sympy(root_p, binary_operators, unary_operators, leaves)
    except Exception:
        expr_p = None
    print("Target expression (true f):")
    if expr_t is not None:
        display(Math(r"f(x) = " + sp.latex(expr_t)))
    else:
        print(seq_true)
    print("Predicted expression:")
    if expr_p is not None:
        display(Math(r"\hat{f}(x) = " + sp.latex(expr_p)))
    else:
        print(seq_pred)
    if expr_t is not None and expr_p is not None:
        match = expressions_functionally_equal(expr_p, expr_t)
        print(f"Functionally equivalent: {match}")

# vec_true and pred_original from earlier cells (attribution and leave-one-out)
show_target_vs_predicted(data_sample, vec_true, pred_original)
'''

def main():
    with open("fresh copy.ipynb") as f:
        nb = json.load(f)

    new_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_1.split("\n")},
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_2.split("\n")},
        {"cell_type": "code", "metadata": {}, "source": XAI_CODE_1.split("\n"), "outputs": [], "execution_count": None},
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_3.split("\n")},
        {"cell_type": "code", "metadata": {}, "source": XAI_CODE_2.split("\n"), "outputs": [], "execution_count": None},
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_4.split("\n")},
        {"cell_type": "code", "metadata": {}, "source": XAI_CODE_3.split("\n"), "outputs": [], "execution_count": None},
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_5.split("\n")},
        {"cell_type": "code", "metadata": {}, "source": XAI_CODE_4.split("\n"), "outputs": [], "execution_count": None},
        {"cell_type": "markdown", "metadata": {}, "source": XAI_MARKDOWN_6.split("\n")},
        {"cell_type": "code", "metadata": {}, "source": XAI_CODE_5.split("\n"), "outputs": [], "execution_count": None},
    ]

    # Ensure source is list of lines (with newlines where needed for markdown)
    for c in new_cells:
        src = c["source"]
        if isinstance(src, list):
            c["source"] = [s if s.endswith("\n") else s + "\n" for s in src]
            if c["source"]:
                c["source"][-1] = c["source"][-1].rstrip("\n")

    nb["cells"].extend(new_cells)
    with open("fresh copy.ipynb", "w") as f:
        json.dump(nb, f, indent=1)
    print("Added Part 8: XAI analysis (math setup, gradient attribution, leave-one-out, entropy, IG, summary).")


if __name__ == "__main__":
    main()
