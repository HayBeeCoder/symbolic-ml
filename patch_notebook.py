#!/usr/bin/env python3
"""Patch v1.ipynb: training curves, prediction examples, interpretability, ablation."""
import json

NEW_TRAIN_FUNCTION = r'''def train(model, train_dataset, test_dataset, batch_size=100, n_steps=50000, lr=1e-3, eval_every=5000, return_history=True):
    """
    Trains the model and returns (model, history) with loss and accuracy curves.
    """
    torch.manual_seed(123)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    history = {"steps": [], "train_losses": [], "test_losses": [], "train_exact": [], "train_func": [], "test_exact": [], "test_func": []}

    def eval_and_record(model, dataset, device_cpu):
        model.to(device_cpu)
        model.eval()
        loss_sum, n_batches = 0.0, 0
        exact_correct = functional_correct = 0
        with torch.no_grad():
            for data_batch, vecs_batch in torch.utils.data.DataLoader(dataset, batch_size=500, shuffle=False):
                logits = model(data_batch, vecs_batch[:, :-1])
                loss_sum += criterion(logits, vecs_batch[:, -1]).item()
                n_batches += 1
                pred = model.inference(data_batch)
                for j in range(pred.shape[0]):
                    pred_seq = [backward_token_map[t.item()] for t in pred[j]]
                    true_seq = [backward_token_map[t.item()] for t in vecs_batch[j]]
                    if "<EOS>" in pred_seq:
                        pred_seq = pred_seq[: pred_seq.index("<EOS>")]
                    if "<EOS>" in true_seq:
                        true_seq = true_seq[: true_seq.index("<EOS>")]
                    if torch.all(pred[j] == vecs_batch[j]):
                        exact_correct += 1
                    try:
                        rp = prefix_sequence_to_tree(pred_seq, binary_operators, unary_operators, leaves)
                        rt = prefix_sequence_to_tree(true_seq, binary_operators, unary_operators, leaves)
                        ep = tree_to_sympy(rp, binary_operators, unary_operators, leaves)
                        et = tree_to_sympy(rt, binary_operators, unary_operators, leaves)
                        if expressions_functionally_equal(ep, et):
                            functional_correct += 1
                    except Exception:
                        pass
        n = len(dataset)
        model.to(device)
        model.train()
        return loss_sum / max(n_batches, 1), exact_correct / n, functional_correct / n

    device_cpu = torch.device("cpu")
    test(model, train_dataset, "train")
    test(model, test_dataset, "test")
    t_loss, t_exact, t_func = eval_and_record(model, train_dataset, device_cpu)
    v_loss, v_exact, v_func = eval_and_record(model, test_dataset, device_cpu)
    history["steps"].append(0)
    history["train_losses"].append(t_loss)
    history["test_losses"].append(v_loss)
    history["train_exact"].append(t_exact)
    history["train_func"].append(t_func)
    history["test_exact"].append(v_exact)
    history["test_func"].append(v_func)

    i = 0
    while i < n_steps:
        for batch_idx, (data_batch, vecs_batch) in enumerate(train_loader):
            optimizer.zero_grad()
            data_batch = data_batch.to(device)
            vecs_batch = vecs_batch.to(device)
            x = torch.arange(vecs_batch.shape[0]).unsqueeze(1).expand(vecs_batch.shape)
            y = torch.arange(vecs_batch.shape[1]).unsqueeze(0).expand(vecs_batch.shape)
            shifts = torch.randint(1, vecs_batch.shape[1], (vecs_batch.shape[0],))
            y = y + shifts.view(-1, 1)
            padded = torch.cat([torch.full_like(vecs_batch, forward_token_map["<PAD>"]), vecs_batch], axis=1)
            vecs_batch = padded[x, y]
            logits = model(data_batch, vecs_batch[:, :-1])
            loss = criterion(logits, vecs_batch[:, -1])
            loss.backward()
            optimizer.step()
            i += 1
            if i % 1000 == 0 or i == 1:
                print(f"{i}/{n_steps}, loss={loss.item():.4f}")
            if i % eval_every == 0:
                t_loss, t_exact, t_func = eval_and_record(model, train_dataset, device_cpu)
                v_loss, v_exact, v_func = eval_and_record(model, test_dataset, device_cpu)
                history["steps"].append(i)
                history["train_losses"].append(t_loss)
                history["test_losses"].append(v_loss)
                history["train_exact"].append(t_exact)
                history["train_func"].append(t_func)
                history["test_exact"].append(v_exact)
                history["test_func"].append(v_func)
                print(f"  -> train loss={t_loss:.4f} exact={t_exact:.4f} func={t_func:.4f} | test loss={v_loss:.4f} exact={v_exact:.4f} func={v_func:.4f}")
                test(model, train_dataset, "train")
                test(model, test_dataset, "test")
                model.to(device)
                model.train()
            if i >= n_steps:
                break

    if return_history:
        return model, history
    return model
'''

CURVES_PLOT_CODE = '''
# --- Training and test curves ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
steps = train_history["steps"]
axes[0].plot(steps, train_history["train_losses"], "b-o", label="Train", markersize=4)
axes[0].plot(steps, train_history["test_losses"], "r-s", label="Test", markersize=4)
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Loss")
axes[0].set_title("Loss curves")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[1].plot(steps, train_history["train_exact"], "b-o", label="Train exact", markersize=4)
axes[1].plot(steps, train_history["test_exact"], "r-s", label="Test exact", markersize=4)
axes[1].set_xlabel("Step")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Exact sequence accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[2].plot(steps, train_history["train_func"], "b-o", label="Train func", markersize=4)
axes[2].plot(steps, train_history["test_func"], "r-s", label="Test func", markersize=4)
axes[2].set_xlabel("Step")
axes[2].set_ylabel("Accuracy")
axes[2].set_title("Functional equivalence accuracy")
axes[2].legend()
axes[2].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
'''

PREDICTION_EXAMPLES_CODE = '''
def plot_prediction_examples(model, dataset, indices=None, n_examples=8):
    """Plot target vs predicted expressions and their curves for a few examples."""
    if indices is None:
        indices = list(range(min(n_examples, len(dataset))))
    model.eval()
    data_list, vecs_list = [], []
    for i in indices:
        d, v = dataset[i]
        data_list.append(d)
        vecs_list.append(v)
    data_batch = torch.stack(data_list).unsqueeze(0).squeeze(0)
    vecs_batch = torch.stack(vecs_list).unsqueeze(0).squeeze(0)
    with torch.no_grad():
        preds = model.inference(data_batch)
    x_plot = np.linspace(-1, 1, 100)
    n = len(indices)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.2 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for idx, (i, pred, target) in enumerate(zip(indices, preds, vecs_batch)):
        seq_pred = [backward_token_map[t.item()] for t in pred]
        seq_true = [backward_token_map[t.item()] for t in target]
        if "<EOS>" in seq_pred:
            seq_pred = seq_pred[: seq_pred.index("<EOS>")]
        if "<EOS>" in seq_true:
            seq_true = seq_true[: seq_true.index("<EOS>")]
        try:
            root_true = prefix_sequence_to_tree(seq_true, binary_operators, unary_operators, leaves)
            expr_true = tree_to_sympy(root_true, binary_operators, unary_operators, leaves)
        except Exception:
            expr_true = sp.sympify("0")
        try:
            root_pred = prefix_sequence_to_tree(seq_pred, binary_operators, unary_operators, leaves)
            expr_pred = tree_to_sympy(root_pred, binary_operators, unary_operators, leaves)
        except Exception:
            expr_pred = None
        match = "✓" if (expr_pred is not None and expressions_functionally_equal(expr_pred, expr_true)) else "✗"
        axes[idx, 0].axis("off")
        axes[idx, 0].text(0.1, 0.85, f"Target:  ${sp.latex(expr_true)}$", fontsize=11)
        axes[idx, 0].text(0.1, 0.45, f"Pred:    ${sp.latex(expr_pred) if expr_pred is not None else 'invalid'}$", fontsize=11)
        axes[idx, 0].text(0.1, 0.1, f"Match: {match}", fontsize=12)
        axes[idx, 1].set_title(f"Example {i}")
        fn_true = sp.lambdify(sp.symbols(leaves), expr_true, "numpy")
        y_true = fn_true(x_plot)
        if np.isscalar(y_true):
            y_true = np.full_like(x_plot, y_true)
        axes[idx, 1].plot(x_plot, y_true, "b-", label="Target")
        if expr_pred is not None:
            try:
                fn_pred = sp.lambdify(sp.symbols(leaves), expr_pred, "numpy")
                y_pred = fn_pred(x_plot)
                if np.isscalar(y_pred):
                    y_pred = np.full_like(x_plot, y_pred)
                axes[idx, 1].plot(x_plot, y_pred, "r--", label="Pred")
            except Exception:
                pass
        axes[idx, 1].legend(loc="best", fontsize=8)
        axes[idx, 1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Show a few test examples (run after training)
plot_prediction_examples(model, test_dataset, indices=list(range(8)))
'''

INTERPRETABILITY_CODE = '''
# --- Interpretability: which input points does the model "attend" to? ---
def input_importance_gradient(model, data, vec_true, criterion, device=torch.device("cpu")):
    """Compute gradient of next-token loss w.r.t. each input point (x_i, f(x_i))."""
    model.to(device)
    model.eval()
    data = data.unsqueeze(0).clone().requires_grad_(True)
    data = data.to(device)
    pad = forward_token_map["<PAD>"]
    x_in = torch.full((1, model.T - 1), pad, dtype=torch.long, device=device)
    logits = model(data, x_in)
    # Target: first token of the sequence (what we predict with empty prefix)
    target = vec_true[0:1]
    loss = criterion(logits, target)
    loss.backward()
    grad = data.grad[0].abs().sum(dim=1)
    return grad.detach().cpu().numpy()

def plot_input_importance(model, dataset, example_idx=0, device=torch.device("cpu")):
    """Plot data points with size/color indicating importance to the model."""
    data, vecs = dataset[example_idx]
    data = data.to(device)
    vecs = vecs.to(device)
    criterion = nn.CrossEntropyLoss()
    importance = input_importance_gradient(model, data, vecs, criterion, device)
    importance = importance / (importance.max() + 1e-8)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = ax.scatter(data[:, 0].numpy(), data[:, 1].numpy(), c=importance, s=20 + 80 * importance, cmap="hot", alpha=0.8)
    plt.colorbar(sc, label="Input importance (gradient magnitude)")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_title("Which data points does the model use most? (larger = more important)")
    plt.tight_layout()
    plt.show()

# Token-level confusion: which tokens are confused with which?
def token_confusion_matrix(model, dataset, max_samples=2000):
    """Compute confusion matrix of predicted vs true token (position by position)."""
    model.eval()
    n_tok = len(forward_token_map)
    cm = np.zeros((n_tok, n_tok))
    loader = torch.utils.data.DataLoader(dataset, batch_size=100, shuffle=False)
    with torch.no_grad():
        for data_batch, vecs_batch in loader:
            pred = model.inference(data_batch)
            for b in range(pred.shape[0]):
                for t in range(min(pred.shape[1], vecs_batch.shape[1])):
                    pt = pred[b, t].item()
                    tt = vecs_batch[b, t].item()
                    if tt == forward_token_map["<PAD>"]:
                        continue
                    cm[tt, pt] += 1
    return cm

# Run interpretability (after training)
print("Input importance for one test example:")
plot_input_importance(model, test_dataset, example_idx=0)
cm = token_confusion_matrix(model, test_dataset)
fig, ax = plt.subplots(figsize=(8, 6))
tok_labels = [str(backward_token_map.get(i, "?")) for i in range(cm.shape[0])]
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(cm.shape[0]))
ax.set_yticks(range(cm.shape[0]))
ax.set_xticklabels(tok_labels)
ax.set_yticklabels(tok_labels)
ax.set_xlabel("Predicted token")
ax.set_ylabel("True token")
plt.colorbar(im, label="Count")
plt.title("Token confusion matrix (next-token prediction)")
plt.tight_layout()
plt.show()
'''

ABLATION_CODE = '''
# --- Ablation studies: vary model size, depth, learning rate ---
def run_ablation_study(train_dataset, test_dataset, n_steps=10000, eval_every=5000):
    """Run training with different configs and return test functional accuracy."""
    results = []
    configs = [
        {"name": "baseline (d=128, L2)", "d_model": 128, "n_enc_layers": 2, "n_dec_layers": 2, "lr": 1e-3},
        {"name": "smaller (d=64)", "d_model": 64, "n_enc_layers": 2, "n_dec_layers": 2, "lr": 1e-3},
        {"name": "larger (d=256)", "d_model": 256, "n_enc_layers": 2, "n_dec_layers": 2, "lr": 1e-3},
        {"name": "shallow enc (L=1)", "d_model": 128, "n_enc_layers": 1, "n_dec_layers": 2, "lr": 1e-3},
        {"name": "deeper (L=3)", "d_model": 128, "n_enc_layers": 3, "n_dec_layers": 3, "lr": 1e-3},
        {"name": "higher lr (3e-3)", "d_model": 128, "n_enc_layers": 2, "n_dec_layers": 2, "lr": 3e-3},
        {"name": "lower lr (3e-4)", "d_model": 128, "n_enc_layers": 2, "n_dec_layers": 2, "lr": 3e-4},
    ]
    for cfg in configs:
        name = cfg["name"]
        lr = cfg.get("lr", 1e-3)
        model_kwargs = {k: v for k, v in cfg.items() if k not in ("name", "lr")}
        torch.manual_seed(123)
        m = SeqFCN(N, T, n_tokens, **model_kwargs)
        print(f"Training: {name}")
        m, hist = train(m, train_dataset, test_dataset, n_steps=n_steps, eval_every=eval_every, lr=lr)
        test_func = hist["test_func"][-1] if hist["test_func"] else 0
        results.append({"name": name, "test_func": test_func})
    return results

ablation_results = run_ablation_study(train_dataset, test_dataset, n_steps=15000, eval_every=5000)
fig, ax = plt.subplots(figsize=(10, 5))
names = [r["name"] for r in ablation_results]
accs = [r["test_func"] for r in ablation_results]
bars = ax.barh(names, accs, color="steelblue", alpha=0.8)
ax.set_xlabel("Test functional accuracy")
ax.set_title("Ablation study: effect of architecture and learning rate")
ax.set_xlim(0, 1)
for bar, a in zip(bars, accs):
    ax.text(a + 0.01, bar.get_y() + bar.get_height() / 2, f"{a:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.show()
'''


def main():
    with open("v1.ipynb") as f:
        nb = json.load(f)

    # Clear outputs to reduce file size
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    src = "".join(nb["cells"][33]["source"])

    # Replace train function: from "def train(model," to "return model\n\n" (before "def test")
    start = src.find("def train(model,")
    end = src.find("\ndef test(model,")
    if start == -1 or end == -1:
        raise SystemExit("Could not find train/test boundaries")
    old_train = src[start:end]
    new_src = src[:start] + NEW_TRAIN_FUNCTION + "\n\n" + src[end:]
    src = new_src

    # Ensure we have "model, train_history = train(...)"
    if "model, train_history = train(model," not in src:
        src = src.replace("model = train(model, train_dataset, test_dataset)", "model, train_history = train(model, train_dataset, test_dataset)")

    # Append curves plot after "plt.show()" that ends the test() plotting (last plt.show() in cell)
    # We append after "model, train_history = train(...)"
    insert_after = "model, train_history = train(model, train_dataset, test_dataset)"
    if insert_after in src and "train_history[\"steps\"]" not in src:
        src = src.replace(insert_after, insert_after + "\n" + CURVES_PLOT_CODE.strip())

    nb["cells"][33]["source"] = [line + "\n" for line in src.split("\n")[:-1]] + ([src.split("\n")[-1]] if src.split("\n")[-1] else [])

    # Insert new cells after 33
    new_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["## Part 3d: Prediction examples (target vs predicted)\n", "\n", "Below we show for a few test examples: the **target** expression, the **predicted** expression, and whether they are functionally equivalent. We also plot the two curves over $x \\in [-1,1]$ so you can see how close the prediction is.\n"]},
        {"cell_type": "code", "metadata": {}, "source": [PREDICTION_EXAMPLES_CODE]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## Part 3e: Model interpretability\n", "\n", "To understand what the model is doing we use two simple ideas:\n", "1. **Input importance**: For one example $\\mathscr{D}$, we compute the gradient of the loss with respect to each input point $(x_i, f(x_i))$. Large gradient magnitude means that point strongly influences the prediction — an intuitive \"which data points does the model look at?\".\n", "2. **Token confusion matrix**: For next-token predictions, we count how often the model predicts token $j$ when the true token was $i$. This shows which symbols are confused with which.\n"]},
        {"cell_type": "code", "metadata": {}, "source": [INTERPRETABILITY_CODE]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## Part 3f: Ablation studies\n", "\n", "We compare different choices: **model width** (d_model), **depth** (number of encoder/decoder layers), and **learning rate**. Each configuration is trained for the same number of steps; we report test functional accuracy. This helps identify what matters most for performance.\n"]},
        {"cell_type": "code", "metadata": {}, "source": [ABLATION_CODE]},
    ]
    # Insert new cells only if Part 3d is not already present
    if not any("Part 3d: Prediction examples" in "".join(c.get("source", [])) for c in nb["cells"]):
        nb["cells"] = nb["cells"][:34] + new_cells + nb["cells"][34:]

    with open("v1.ipynb", "w") as f:
        json.dump(nb, f, indent=1)

    print("Patched v1.ipynb: train() returns history, curves plot, prediction examples, interpretability, ablation.")


if __name__ == "__main__":
    main()
