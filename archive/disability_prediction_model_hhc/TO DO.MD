5.  https://www.sciencedirect.com/science/article/abs/pii/S1386505621000927
6.  https://intuitionlabs.ai/articles/icd-10-code-embedding-vector-spaces

Feature interaction
Effect of X1 depends on X2
New information emerges when features combine.
Example:
Age AND income together predict loan default
Temperature affects yield only if rainfall is low
These are orthogonal concepts.
​
![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)

---

No, people under 65 are not only eligible for Medicare due to disability. Medicare is available to individuals under 65 who meet specific criteria, including:

Receiving Social Security Disability Insurance (SSDI) benefits for 24 months (after a 5-month waiting period from the disability onset date).
Diagnosed with End-Stage Renal Disease (ESRD) — coverage begins either on the first day of the first month of home dialysis, or the first day of the fourth month of inpatient/clinic dialysis, or the month of a kidney transplant.
Diagnosed with Amyotrophic Lateral Sclerosis (ALS) — Medicare coverage starts the month they receive their first SSDI payment.

---

The AHRQ-Elixhauser Comorbidity Software Refined for ICD-10-CM is a tool developed by the Agency for Healthcare Research and Quality (AHRQ) to identify 38 pre-existing conditions based on secondary diagnoses in hospital administrative data using ICD-10-CM codes.
It was originally developed for ICD-9-CM and later refined for ICD-10-CM, transitioning from a beta version to a finalized release starting with version 2021.1.
This refinement increased the number of comorbidity measures from 29 to 38, achieved by adding three new measures, modifying five existing ones to create 12 more specific measures, and discontinuing one measure.
The software uses diagnosis codes and, where applicable, Present on Admission (POA) indicators to determine whether a condition was present before hospitalization or developed during the stay.

Exclusive Feature Bundling (EFB) is a key technique in LightGBM designed to improve computational efficiency when dealing with high-dimensional, sparse datasets, particularly those with one-hot encoded categorical features.
The core idea behind EFB is that many sparse features are mutually exclusive, meaning they rarely, if ever, take non-zero values simultaneously for the same data instance.
LightGBM models this relationship as a graph coloring problem, where features are nodes and edges represent conflicts (non-zero co-occurrence), and then applies a greedy algorithm to assign features to bundles such that conflicting features are not grouped together.
Once bundled, the non-zero values of the constituent features are mapped to distinct, offset ranges within a single histogram bin, ensuring that split points on the bundled feature correspond accurately to splits on the original features.
This bundling reduces the number of features processed during histogram construction, significantly accelerating training and improving memory efficiency, with experiments showing up to 20 times faster training compared to conventional GBDT while maintaining similar accuracy.

https://www.statisticssolutions.com/free-resources/directory-of-statistical-analyses/assumptions-of-logistic-regression/

Comorbidity Index Approach
Map raw ICD-10 codes to established indices like Charlson Comorbidity Index (CCI) or Elixhauser, which define 17-38 binary comorbidity groups with ICD-10 algorithms. Compute a scalar score (e.g., weighted sum for CCI) or binary flags as features; software like AHRQ's Elixhauser tool refines this for ICD-10-CM. This aggregates codes into low-dimensional, interpretable variables predictive of outcomes like mortality.

# WHY AGE AT ADMIT < 65 AND INS PLAN MEDICARE

what is a proxy feature?

A proxy feature is a variable you use as a stand-in (approximation) for something you really care about but can’t measure perfectly in your raw data.

In your case

You really care about:

“Is/was this person SSDI-disabled, and when did that start?”

But in the patient table you don’t have a clean “SSDI onset date” for everyone. What you do have is:

insurance plan text (may contain “Medicare”)

age at admit

So you create:

Medicare_U65_Flag = 1 if (insurance contains Medicare) AND (age < 65)

That flag is a proxy for disability because it often correlates with SSDI disability — but it’s not guaranteed to be correct.

Why use a proxy feature?

Because even if it’s imperfect, it can help the model or your workflows by capturing useful signal.

Example:

Someone with Medicare under 65 is more likely to have chronic conditions, higher utilization, etc.

Even if you don’t know their official SSDI onset date, that indicator can still be informative.

What a proxy feature is not

It’s not the official “truth label” (ground truth) for training outcomes.

So:

Outcome / label (best): ssdi_approved_onset_date_c (from Sugar) → “true SSDI event”

Proxy feature: Medicare_U65_Flag (from patient) → “looks like disability”

Quick analogy

If you want to predict “rain,” but you don’t have a rain sensor:

“people carrying umbrellas” is a proxy feature.
Helpful, correlated — but not perfect.

In your project:

“Medicare + under 65” is the umbrella.

Use the most accurate label when you have it (from SugarClaimants)

Still cover patients not tracked in SugarCRM, using the proxy definition.

![alt text](image-4.png)
