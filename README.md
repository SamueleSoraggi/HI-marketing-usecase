# Marketing case: whom should a bank call?

A Human Intelligence use case. Bayesian uncertainty analysis of a real direct-marketing campaign, ending in concrete **"what if"** questions a marketing manager can act on.

## The decision

A bank runs phone campaigns to sell term deposits. Each call costs money. The manager must decide **whom to call, how often, and through which channel**, and needs to know **how sure** the numbers are, not just a point estimate.

## Data

**UCI Bank Marketing (bank-additional-full)**: 41,188 phone contacts made by a Portuguese bank from May 2008 to November 2010. Each row has client attributes, contact details, the previous campaign's outcome, economic indicators, and whether the client subscribed (`y`).

- Source: [UCI Machine Learning Repository, dataset 222](https://archive.ics.uci.edu/dataset/222/bank+marketing), licensed CC BY 4.0.
- Citation: S. Moro, P. Cortez and P. Rita (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems 62:22–31.
- `data/bank-additional-full.csv` is the unmodified file (SHA-256 `74adfc57…`, 41,188 rows).
- `duration` (call length) is dropped: it is only known after the call, so it cannot guide whom to call.

## Human knowledge in the model

These are set at the top of `analysis.py` and are meant to be changed by the client:

| Assumption | Value | Why it matters |
|---|---|---|
| Cost per call | €5 | Agent time and overhead |
| Net value of one subscription | €60 | Margin on the deposit |
| Break-even conversion rate | 8.3% | = cost / value; below this a call loses money |
| Prior expected conversion rate | 10% | Marketers' experience before seeing data |

## Model

Hierarchical Bayesian logistic regression (PyMC):

- **Job** and **education** get their own effects, partially pooled. A small segment with a lucky streak is pulled towards the average until the data is strong enough.
- Fixed effects: **contact channel** (mobile vs landline), **previous campaign outcome**, **number of calls** this campaign (log scale), and the **3-month Euribor** rate.
- Fitted on a random 80% of contacts; the other 20% are held out to check the predictions.

## The interactive page

`report.qmd` renders to a single interactive web page (Quarto + Observable JS). It explains the Bayesian model in plain language, shows partial pooling live, and turns each what-if question into sliders and buttons that recompute the chart and the answer in the browser from 200 posterior draws (`results/web.json`). Cost per call and value per sale sit in a bar that stays visible while scrolling, and every answer follows them.

Six what-if questions:

1. **Which segments are worth calling?** Call / test first / skip, by probability of beating break-even.
2. **What if the model picks whom to call, for a budget of N calls?** Checked against what really happened on held-out clients; also finds the most profitable budget.
3. **What if we cap the number of calls per client?** Money saved vs sales lost, and the best cap for your numbers.
4. **What if interest rates change?** Conversion vs Euribor, for all clients or one job group.
5. **What if we move landline clients to mobile?**
6. **What if we start with last campaign's buyers?**

## Run it

```bash
pip install -r requirements.txt
python analysis.py        # first run fits the model (~10 min); later runs reuse results/posterior.npz
python test_analysis.py   # sanity checks on the saved results
quarto preview report.qmd # the interactive page (needs internet for the chart libraries)
```

To move the page into the HI homepage, copy `report.qmd`, `styles.css` and `results/web.json` + `results/whatif.json` into a use-case folder there. The "Let's talk" link points to `../about.qmd`, which exists in the homepage repo.

## Caveats

- **Association, not proof of cause.** The data is observational. "Mobile converts better" may partly reflect *who* has a mobile number on file. Scenarios 4 and 5 should be confirmed with a small randomised test before a big change.
- **Interest rates and time overlap.** Low Euribor coincides with the later, smaller campaigns of 2009–2010. The rate effect absorbs some of that.
- **2008–2010 Portugal.** The method transfers; the numbers do not. A Danish client would fit the same model to their own data.
