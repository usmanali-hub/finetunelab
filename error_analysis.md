# Error analysis: numpy_full on the test set

9 misclassified of 189 test examples (8 unique texts; identical short texts repeat).

Per-model error counts: majority 159, sklearn_logreg 7, numpy_full 9, numpy_lora 10. Pairwise prediction disagreement: majority vs sklearn_logreg: 160, majority vs numpy_full: 158, majority vs numpy_lora: 158, sklearn_logreg vs numpy_full: 2, sklearn_logreg vs numpy_lora: 3, numpy_full vs numpy_lora: 3.

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | billing | delivery | bug_report | account_access | returns | feature_request |
| --- | --- | --- | --- | --- | --- | --- |
| billing | 29 | 0 | 0 | 1 | 0 | 0 |
| delivery | 0 | 32 | 1 | 0 | 2 | 0 |
| bug_report | 0 | 0 | 28 | 2 | 0 | 0 |
| account_access | 0 | 0 | 0 | 30 | 0 | 0 |
| returns | 0 | 1 | 0 | 0 | 34 | 0 |
| feature_request | 0 | 0 | 2 | 0 | 0 | 27 |

## Errors by example kind

| Kind | Errors | Test total | Error rate |
| --- | --- | --- | --- |
| ambiguous | 7 | 40 | 0.175 |
| clean | 0 | 116 | 0.000 |
| noisy | 0 | 27 | 0.000 |
| short | 2 | 6 | 0.333 |

## Top confusion pairs

- true **delivery** → predicted **returns**: 2
- true **feature_request** → predicted **bug_report**: 2
- true **bug_report** → predicted **account_access**: 2
- true **billing** → predicted **account_access**: 1
- true **delivery** → predicted **bug_report**: 1
- true **returns** → predicted **delivery**: 1

## Every misclassified test example (unique texts)

- [short, 4 words] "where is my parcel" (x2) — true: delivery, predicted: returns
- [ambiguous, 26 words] "Can you add a button to download invoices from the music player billing page. Uploading photos to the music player fails at 90 percent every time" — true: feature_request, predicted: bug_report
- [ambiguous, 26 words] "I want to dispute a charge of 99 dollars for smart speaker. The password reset link opens the note taking app but shows an error page" — true: billing, predicted: account_access
- [ambiguous, 31 words] "Tracking says my weather app was delivered but the app shows it in transit. I keep getting error E104 when exporting files from the cloud drive. Thank you for your time" — true: delivery, predicted: bug_report
- [ambiguous, 26 words] "The cloud drive drains my battery completely within two hours of use. Someone else may have accessed my smart speaker account, how do I secure it" — true: bug_report, predicted: account_access
- [ambiguous, 31 words] "Text overlaps the buttons on the weather app home screen on small displays. The password reset link opens the cloud drive but shows an error page. Thank you for your time" — true: bug_report, predicted: account_access
- [ambiguous, 21 words] "I wish the weather app had offline mode for travel. The weather app charged me after crashing during checkout, error E402" — true: feature_request, predicted: bug_report
- [ambiguous, 36 words] "Please refund my card for the music player I returned, the money has not arrived. I paid for express shipping on order 2054 but the weather app is still not here. This is urgent, please help" — true: returns, predicted: delivery
