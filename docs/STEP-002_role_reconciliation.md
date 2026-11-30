# STEP-002 — Role and model ownership reconciliation

**Record date:** 2026-11-18 (Asia/Dhaka)  
**Official target:** 2026-11-17 (passed; do not backdate)  
**Recovery target:** 2026-11-18, subject to all five members' availability  
**Status:** In Progress — proposal prepared; team agreement not yet recorded  
**Decision:** D02  
**Proposed matrix:** [responsibility_matrix.csv](./responsibility_matrix.csv)

## Purpose

Resolve the ownership conflict before model work begins. The course guide assigns Logistic Regression, KNN, and SVM implementation to M2 and assigns MLP, tuning, and evaluation to M4. The team plan assigns Logistic Regression, KNN, and SVM to M4 and MLP to M5. The operating system records the team-plan allocation as a proposal, so the five members may agree a different division.

## Named team

| ID | Member | Recorded primary role in the plan |
|---|---|---|
| M1 | Al-Javin Nishu — 232-15-226 | Coordination, scope, dataset, and EDA |
| M2 | Akhtaruzzaman Anik — 232-15-252 | Preprocessing, feature pipeline, and reproducibility |
| M3 | Alzubair Ahmed — 232-15-591 | Tree and ensemble model implementation |
| M4 | Rayan Ahmed — 232-15-847 | Tuning, evaluation, and metric comparison |
| M5 | Nafis Sadiq — 232-15-895 | MLP, explainability, and application integration |

Names and IDs are transcribed from the historical team plan. Verify spelling and IDs against current team records before formal submission.

## Proposed division for team review

- M2 implements Logistic Regression, KNN, and SVM and owns the shared preprocessing contract.
- M3 implements Decision Tree, Random Forest, Extra Trees, and Gradient Boosting.
- M5 implements MLP and coordinates explainability and application integration.
- M4 coordinates training-only tuning for the selected candidates and owns common metrics and evaluation records. Model owners remain responsible for their estimator configs and run integrity.
- M1 coordinates source/scope/EDA records and report integration.
- Each model has an independent reviewer and backup in the proposed matrix. Every member has a proposed presentation section.

This proposal follows the OS's workload-balanced provisional allocation and separates implementation from tuning/evaluation. It is not a team decision or evidence of member consent.

## Required team decision record

Before treating this matrix as final, obtain an explicit response from each of M1–M5:

```text
Member ID:
Decision: APPROVE / CHANGE
If CHANGE: WorkPackage, proposed owner/reviewer/backup, and reason
Date (Asia/Dhaka):
```

M1 records all five responses, any agreed changes, the final version/date, and the meeting or team-channel evidence locator. Silence is not approval. If any member objects or is unavailable, leave D02 open and record an owner/date for resolution. Do not begin model implementation based on this unapproved proposal.

## Completion check

STEP-002 is complete only when every required work package has one accountable owner, a reviewer, a backup, and a due date; all eight model assignments are explicit; report ownership and all five presentation portions are assigned; and the five-member agreement is recorded. The current proposal does not meet the final agreement criterion. G01 remains open until D02 and the other G01 criteria are evidenced.
