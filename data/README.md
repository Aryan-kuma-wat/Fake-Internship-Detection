# Indian internship postings

`india_postings.csv` is empty on purpose. The training data has almost no Indian postings, so this file is where a real local test set goes. Aim for 200 to 300 postings with a mix of fake and genuine.

| Column | Meaning |
|---|---|
| `text` | The full posting, copied exactly |
| `label` | `1` for fake, `0` for genuine |
| `source` | Link or place you found it |
| `collected_on` | Date, as `YYYY-MM-DD` |

## Labelling rules

- Label a posting fake only with evidence: a fee demand, a police or news report, or the named company confirming it isn't theirs.
- Label a posting genuine only if the same role is on the company's own careers page.
- Leave out anything you can't confirm either way. Don't use this project's own checker to decide a label.
- Collect genuine postings from the same places as the fakes. Otherwise the test measures the website, not the scam.
- Replace names, phone numbers and personal email addresses of private people with made-up ones of the same format.
- Never add invented or AI-written postings.

Then run:

```bash
python -m fakejob.external data/india_postings.csv
```

Use this set for testing first. If you later train on part of it, keep the rest untouched.
