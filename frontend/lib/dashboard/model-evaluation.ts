/**
 * Rounded summary of the held-out validation results in evaluation/results_v1_val.json
 * and evaluation/results_v2_val.json. These are research metrics, not live or user data.
 */
export const modelEvaluation = [
  { version: "V1", samples: 216, skipped: 3, rocAuc: 0.670, balancedAccuracyAt075: 0.563 },
  { version: "V2", samples: 219, skipped: 0, rocAuc: 0.603, balancedAccuracyAt075: 0.503 },
] as const;

/** Requested class balance in both held-out result files; V1 skipped three short sequences. */
export const validationClassDistribution = [
  { label: "REAL", samples: 73 },
  { label: "FAKE", samples: 146 },
] as const;
