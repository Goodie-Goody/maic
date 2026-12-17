# Working on MAIC together

`v2` is the branch everything is built on. Nobody needs to know the whole repository to help: reading one result and questioning it is a real contribution.

## How a change gets in

1. **Start from an issue.** Pick one, or open one that says what is wrong or what you want to find out. Assign yourself so that two people don't do the same work.
2. **Make a branch** from `v2`, named after the work: `fix-okx-gap-count`, `check-1744-trades`.
3. **Open a pull request into `v2`** early, as a draft if it isn't finished. Write `Closes #12` so that merging closes the issue.
4. **Someone else reviews it.** Goodness is asked automatically. Tests must pass and every conversation must be resolved before merging.

Commit from your own GitHub account, so that your work carries your name.

## Reviewing without writing code

- **A result:** open its folder in `docs/results/`, check that the number in the text is the number in the table, and that the text doesn't say more than the table does.
- **A decision:** read [ITERATIONS](docs/results/ITERATIONS.md) and ask about anything you can't follow.
- **The paper:** it lives in a separate private repository. Comment on the lines of the open pull request, or open an issue there.

## Rules that keep the study honest

- **Nothing sees the future.** A feature at time *t* uses only data from before *t*.
- **Designs are fixed before results.** Once a `*_DESIGN.md` has been run, it is not edited. New ideas get a new design.
- **Everything tried is logged**, also what didn't work.
- **Data problems are written down**, not quietly fixed.
- **CryptoHFTData files are never committed or shared.** Each person uses their own access.
- **Keys stay in `.env`**, which git ignores.

## Authorship

Authorship follows what each person did on the version being published, agreed by all authors before it is posted. The paper has an "Author contributions" section: check that yours is right. Help that doesn't amount to authorship is thanked in the acknowledgements.
