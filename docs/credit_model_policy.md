# Sample Credit Model Risk Policy

> Illustrative internal policy written for this project. It is modelled on widely used principles
> (model risk management guidance such as US SR 11-7, the RBI Fair Practices Code for lenders, and
> India's Digital Personal Data Protection Act 2023) but is NOT a copy of, or substitute for, any regulation.

## 1. Scope and model inventory
This policy applies to every model used to approve, price or limit credit, including retail
Probability of Default (PD) scorecards. Every model must be recorded in the model inventory with a
named model owner, a model validator independent of the developer, its intended use, and its risk tier.
A PD model that drives automated loan decisions is a Tier 1 (high-risk) model.

## 2. Roles and responsibilities
The first line (business and model developers) builds and runs the model and owns its data. The second
line (Risk Management and Compliance) sets standards, validates models independently and monitors them.
The third line (Internal Audit) gives independent assurance that this framework works. No person may
both develop and approve the same model.

## 3. Data quality standards
Critical model fields (income, age, repayment history) must be at least 95% complete. Any critical
field with more than 5% missing values is a data-quality breach that must be reported to the data
owner and fixed at the source system, not only patched inside the model. Values that are impossible
(such as an age below 18, or system codes like 96 or 98 stored as counts) must be excluded and logged.
Duplicate customer records must be removed before training. Every cleaning rule must be documented so
that the model can be reproduced.

## 4. Model development and validation
Models must be validated before first use and at least once a year after that. Validation covers
conceptual soundness, data quality, discriminatory power and calibration. A retail PD scorecard is
expected to reach a Gini of at least 0.40 (AUC 0.70) and a KS of at least 0.30 on a hold-out sample.
Predicted default rates must be within 20% (relative) of actual default rates for each risk band;
larger gaps require recalibration.

## 5. Explainability and adverse-action reasons
Lenders must be able to explain every credit decision. When an application is declined or referred,
the system must record the top three factors that increased the applicant's risk, in plain language,
and these must be available to the customer on request. Black-box models are only allowed when a
reliable explanation method (such as SHAP) is in place and has been validated.

## 6. Fairness and non-discrimination
Credit decisions must not discriminate on the basis of gender, religion, caste, disability or other
protected characteristics. Approval rates are monitored across customer groups, including age bands (for example younger versus older applicants).
If the approval rate of any group is below 80% of the most-approved group (the four-fifths rule), the
model owner must document a business justification, test less discriminatory alternatives (for
example removing the sensitive feature and checking proxies), and obtain sign-off from the Model Risk
Committee before the model stays in use. Removing a sensitive feature is not enough on its own,
because other features can act as proxies for it.

## 7. Ongoing monitoring
Models in production are monitored monthly. Population Stability Index (PSI) is calculated for the
score and each input feature against the development sample. PSI below 0.10 means stable; 0.10 to
0.25 means monitor and investigate the cause; above 0.25 means the model owner must escalate to the
Model Risk Committee within 10 working days and consider recalibration or redevelopment.

## 8. Decision cut-offs and approval authority
Score cut-offs that decide approve, refer and decline are approved by the Credit Committee and reviewed
every six months. Referred applications must be reviewed by a human underwriter. Overrides of the model
decision must be recorded with a reason and are monitored; an override rate above 10% triggers a review.

## 9. Use of Generative AI
Generative AI tools may be used to summarise findings and answer policy questions, but not to make
credit decisions. Personal data (names, PAN, Aadhaar, phone numbers, account numbers) must be masked
before any text is sent to an external AI service. Every prompt and response must be logged for audit.
GenAI output that is shared with clients or regulators must be reviewed by a person first.

## 10. Data protection and retention
Personal data is processed only for the stated lending purpose, kept no longer than needed, and access
is limited to authorised staff. Training data copies must be stored in approved locations, and any
data breach must be reported to the Data Protection Officer immediately.

## 11. Issue management
Every control failure is logged in the risk register with a rating, an owner and a target date.
High-rated issues must have a remediation plan within 30 days. Issues are closed only after the fix
is tested.
