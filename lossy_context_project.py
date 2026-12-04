import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import subprocess


@app.cell
def _():
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    pio.templates.default = "plotly_dark"
    import pandas as pd
    import os.path

    return go, np, pd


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

    Let's import datasets and the functions given in the assignment sheet.
    """)


@app.cell
def _(pd):
    df_ns_all_stories = pd.read_csv("data/natural_stories/naturalstories_RTS/all_stories.tok", sep="\t") 
    df_ns_processed = pd.read_csv("data/natural_stories/naturalstories_RTS/processed_RTs.tsv", sep="\t")

    # import surprisal functions
    from lib import lossy_surprisal as surp

    return df_ns_all_stories, surp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Then, let's get all stories as lists of words :
    """)


@app.cell
def _(df_ns_all_stories):
    df_ns_sentences = (
        df_ns_all_stories.sort_values("zone")
        .groupby(by="item")
        .agg(list)
        .drop(columns="zone")
        .rename(columns={"word": "sentences"})
    )
    print(df_ns_sentences)
    return (df_ns_sentences,)


@app.cell
def _(df_ns_all_stories, df_ns_sentences, mo, surp):
    from alive_progress import alive_bar

    #ctx = "Bob threw the old trash".split()
    #print(surp.full_surprisal(ctx, "out"), surp.lossy_surprisal(ctx, "out", lam=2))

    # MAX_SENT_LEN = df_ns_sentences.sentences.apply(len).max()
    # full_surp = np.empty((len(df_ns_sentences), MAX_SENT_LEN))

    full_surp_mat = [[] for _ in range(len(df_ns_all_stories))]

    def full_surp_at(sentence: list[str], position: int) -> float:
        result = surp.full_surprisal(sentence[:position],
                                     sentence[position])
        #print(round(result, 3), end=", ")
        return result


    NB_STEPS = int(df_ns_sentences.sentences.apply(len).sum())

    with mo.status.progress_bar(total=NB_STEPS) as progress:
        for idx, sentence in enumerate(df_ns_sentences.sentences):
            for position in range(1, len(sentence)):
                full_surp_mat[idx].append(full_surp_at(sentence, position))
                progress.update()

    print(full_surp_mat)


    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2 : Predictions for StructuralCost

    Let's first import datasets
    """)


@app.cell
def _(mo):
    _df = mo.sql(
        f"""
        df_control = pd.read_csv("data/structural_cost/structural_cost_control.csv")
        df_critical = pd.read_csv("data/structural_cost/structural_cost_critical.csv")
        print(df_control)
        """
    )


@app.cell
def _(df_control):
    df_control[df_control.participantID == "P1"][df_control.sentID_in_dataset == 3008]


@app.cell
def _(df_control):
    df_control.nsubj_i + df_control.dep_length + 1


if __name__ == "__main__":
    app.run()
