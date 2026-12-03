---
name: credit-analysis
description: How to analyse a client's credit request and write the credit memo, from the client's record, three years of financial statements and their ratios.
---

# Credit analysis

## 1. The request
You need the client, the amount (in thousands of euros), the purpose and the duration.
Ask the relationship manager for anything missing before going on.

## 2. The facts
Call `get_client` and `analyse_statements` together. The first gives the sector, years as a
client, credit lines in place and repayment history. The second gives three years of
figures, the notes, and the ratios computed by code: never compute one yourself.

## 3. One-off items
When `analyse_statements` says there is something `to_decide`, read that year's notes. A
gain that will not recur (the sale of a building, say) inflates EBITDA: use
`ratios_without_other_income`, and say in the memo why. Otherwise use
`ratios_as_reported`.

| Ratio | Sound | Watch | Weak |
|---|---|---|---|
| Net debt / EBITDA | under 3 | 3 to 4.5 | over 4.5, or EBITDA negative |
| Debt service cover | over 1.25 | 1 to 1.25 | under 1 |
| Interest cover | over 4 | 2 to 4 | under 2 |
| Equity ratio | over 30% | 20 to 30% | under 20% |

Look at the trend over the three years as much as at the last year. Then the new credit:
can the company carry it on top of the debt it has?

## 4. Recommendation
- **favourable**: ratios sound, trend stable or improving, repayments on time.
- **favourable_with_conditions**: some ratios to watch, or a specific risk; name the
  conditions (a guarantee, a lower amount, covenants, a shorter term).
- **unfavourable**: weak ratios, a declining trend, or the new credit beyond what the
  company can repay.

## 5. The memo
Plain text, no tables, no markdown: about 150 words, read on a phone. Five short lines:
1. **Request**: client, amount, purpose, duration.
2. **Client**: sector, years as a client, credit in place, how they repaid.
3. **Numbers**: the three or four that decide (with the year), and which EBITDA they stand
   on and why.
4. **Strengths and risks**: two or three of each, in a few words.
5. **Recommendation**: the recommendation, the conditions if any, and why, in one sentence.

Write it once, directly as the `memo` of `submit_memo`: the relationship manager reads it in
the chat and approves it. After the approval, answer in the chat with one sentence: that it
was submitted, and the recommendation.
