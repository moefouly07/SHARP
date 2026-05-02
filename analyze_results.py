import pandas as pd
import config

results_file = config.RESULTS_DIR / "walk_forward_results.csv"

if not results_file.exists():
    print(f"[ERR] File not found: {results_file}")
    exit(1)

df = pd.read_csv(results_file)

print("=" * 60)
print(" Walk-Forward Backtest — Final Results")
print("=" * 60)

print(f"\nTotal Windows: {len(df)}")
print(f"\nAverage Accuracy:   {df['accuracy'].mean():.2%} (±{df['accuracy'].std():.2%})")
print(f"Average Log Loss:   {df['log_loss'].mean():.4f}")
print(f"Average Brier Score:{df['brier_score'].mean():.4f}")
print(f"Average AUC:        {df['auc'].mean():.4f}")

above_60 = (df['accuracy'] > 0.60).sum()
above_65 = (df['accuracy'] > 0.65).sum()
above_70 = (df['accuracy'] > 0.70).sum()

print(f"\nWindows above 60% accuracy: {above_60} / {len(df)}")
print(f"Windows above 65% accuracy: {above_65} / {len(df)}")
print(f"Windows above 70% accuracy: {above_70} / {len(df)}")

print("\n" + "=" * 60)
print(" Top 5 Best Windows (by accuracy)")
print("=" * 60)
print(df.nlargest(5, 'accuracy')[['window', 'accuracy', 'log_loss', 'auc']].to_string(index=False))

print("\n" + "=" * 60)
print(" Bottom 5 Worst Windows (by accuracy)")
print("=" * 60)
print(df.nsmallest(5, 'accuracy')[['window', 'accuracy', 'log_loss', 'auc']].to_string(index=False))