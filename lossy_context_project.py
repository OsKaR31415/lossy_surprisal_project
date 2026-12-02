import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import subprocess

    return (subprocess,)


@app.cell
def _():
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    pio.templates.default = "plotly_dark"
    import pandas as pd
    import os.path

    return go, np, os, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 1 — Computing the Predictors and Preparing the Tables

    ## Exercise 1

    ### (a)
    """)


@app.cell
def _(go, np):
    X = np.linspace(0, 20, 1000)

    fig = go.Figure()
    for lambda_val in [1, 2, 4, 8]:
        fig.add_trace(go.Scatter(x=X, y=np.exp(- X / lambda_val), name=f"λ = {lambda_val}"))

    fig.add_hline(y=0.5, line_dash="dash")
    fig.update_layout(
        title=dict(
            text="$\\rho(d) \\text{ for different values of } \\lambda$",
        ),
        xaxis=dict(
            title=dict(
                text="$\\text{distance } d$",
            )
        ),
        yaxis=dict(
            title=dict(
                text="$\\text{probability } \\rho(d)$",
            )
        )
    )

    fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    \[\begin{align}
    \rho(d) = \frac{1}{2} &\iff e^{ - \frac{d}{\lambda} } = \frac{1}{2} \\
    &\iff - \frac{d}{\lambda} = \operatorname{ln}\left( \frac{1}{2} \right) \\
    &\iff d = - \lambda \operatorname{ln}\left( \frac{1}{2} \right) \\
    &\iff d = \lambda \cdot \operatorname{ln}(2) & \text{car } -\operatorname{ln}\left(\frac{1}{2}\right) = \operatorname{ln}(2)
    \end{align}\]
    So, here is, for each value of $\lambda$, the distance at which a word is kept with at least probability $\frac{1}{2}$ :

    | $\lambda =$                                                                         | 1   | 2   | 4   | 8   |
    | --------------------------------------------------------------------------------- | --- | --- | --- | --- |
    | $\left\lfloor \lambda\cdot \operatorname{ln}\left( 2 \right) \right\rfloor =$ | 0   | 1   | 2   | 5   |

    The word just before the target will be erased with probability $\rho(1) = e^{ - \frac{1}{\lambda} }$ :

    | $\lambda =$                           | 1      | 2     | 4      | 8      |
    | ----------------------------------- | ------ | ----- | ------ | ------ |
    | $e^{ - \frac{1}{\lambda} } \approx$ | $0.37$ | $0.6$ | $0.78$ | $0.88$ |

    This shows that words at distance 1 in the context have a non-zero probability to be erased.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### (b) full surprisal

    Let's import datasets and define the functions given in the assignment sheet.
    """)


app._unparsable_cell(
    r"""
    if not os.path.isfile():
    """,
    name="_",
)


@app.cell
def _(np):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(dev).eval()

    def surprisal_batch(contexts, target):
        """-log2 P(target | context) in bits for each context (a list of words)."""
        tgt = tok.encode(" " + target)
        seqs = [[tok.bos_token_id] + (tok.encode(" ".join(c)) if c else []) + tgt for c in contexts]
        lens = torch.tensor([len(s) for s in seqs])
        ids = torch.full((len(seqs), int(lens.max())), tok.eos_token_id)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = torch.tensor(s)
        mask = (torch.arange(ids.shape[1])[None, :] < lens[:, None]).long()
        with torch.no_grad():
            logp = torch.log_softmax(lm(ids.to(dev), attention_mask=mask.to(dev)).logits, dim=-1)
        out = []
        for b, s in enumerate(seqs):
            n = len(s) - len(tgt) # position of the first target token
            out.append(-sum(logp[b, n - 1 + j, t].item() for j, t in enumerate(tgt)) / np.log(2))
        return np.array(out)

    rng = np.random.default_rng(0)

    def sample_memory(context_words: str, lam: int|float, D=20):
        """
        Keep each of the last D words with probability exp(-d/lam), d = distance to target.
        Args:
            context_words (str): The words.
            lam (float): lambda, the parameter for the probability distribution.
            D (int): The (maximum) number of words of context to keep.
        """
        ctx = context_words[-D:]
        d = np.arange(len(ctx), 0, -1)
        keep = rng.random(len(ctx)) < np.exp(-d / lam)
        return [w for w, k in zip(ctx, keep) if k]

    def full_surprisal(context_words, target, W=200):
        return surprisal_batch([context_words[-W:]], target)[0]

    def lossy_surprisal(context_words, target, lam, S=20, D=20):
        return surprisal_batch([sample_memory(context_words, lam, D)
                                for _ in range(S)], target).mean()

    """
    ctx = "Bob threw the old trash".split()
    print(full_surprisal(ctx, "out"), lossy_surprisal(ctx, "out", lam=2))
    # """


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2 : Predictions for StructuralCost

    Let's first import datasets
    """)


@app.cell
def _(os, pd, subprocess):
    if not os.path.isfile("structural_cost_control.csv"):
        #! wget -O structural_cost_control.csv -q https://api.nakala.fr/data/10.34847/nkl.7c467lyv/62073c6fe97d38ba2b568ea1a67272649b77f97a
        subprocess.call(['wget', '-O', 'structural_cost_control.csv', '-q', 'https://api.nakala.fr/data/10.34847/nkl.7c467lyv/62073c6fe97d38ba2b568ea1a67272649b77f97a'])
    if not os.path.isfile("structural_cost_critical.csv"):
        #! wget -O structural_cost_critical.csv -q https://api.nakala.fr/data/10.34847/nkl.7c467lyv/1dac5f365b582be4b8c8a676a05e31bf7a65d461
        subprocess.call(['wget', '-O', 'structural_cost_critical.csv', '-q', 'https://api.nakala.fr/data/10.34847/nkl.7c467lyv/1dac5f365b582be4b8c8a676a05e31bf7a65d461'])


    df_control = pd.read_csv("structural_cost_control.csv")
    df_critical = pd.read_csv("structural_cost_critical.csv")
    print(df_control)
    return (df_control,)


@app.cell
def _(df_control):
    df_control[df_control.participantID == "P1"][df_control.sentID_in_dataset == 3008]


@app.cell
def _(df_control):
    df_control.nsubj_i + df_control.dep_length + 1


if __name__ == "__main__":
    app.run()
