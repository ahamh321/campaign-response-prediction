export type Client = {
  age: number; job: string; marital: string; education: string; default: string;
  housing: string; loan: string; contact: string; month: string; day: number;
  campaign: number; pdays: number; previous: number; poutcome: string;
}
export type Prediction = {
  prediction: 'yes' | 'no'; subscribed: boolean;
  probabilities: { yes: number; no: number }; model_version: string;
}
export type Metrics = {
  dataset: string; rows: number; train_rows: number; test_rows: number;
  accuracy: number; precision: number; recall: number; f1: number; roc_auc: number;
  confusion_matrix: number[][]; confusion_matrix_labels: string[];
  target_distribution: Record<string, number>;
}
