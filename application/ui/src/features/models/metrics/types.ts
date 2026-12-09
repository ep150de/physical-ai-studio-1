export interface MetricsEntry {
    epoch: number | null;
    step: number;
    train_loss: number | null | undefined;
    val_loss: number | null | undefined;
    // Optional Reinforcement Learning (PPO) metrics streamed from log.jsonl
    mean_return?: number | null;
    mean_ep_len?: number | null;
    fps?: number | null;
    kl?: number | null;
    action_std?: number | null;
    track_linear_velocity?: number | null;
    upright?: number | null;
    air_time?: number | null;
    // Dynamic columns, e.g. `lr-AdamW_pg1` and `val_action_error_<joint>`.
    [key: string]: number | null | undefined;
}

export const hasMetricValue = (entry: MetricsEntry, getY: MetricLine['getY'], lines?: MetricLine[]): boolean =>
    lines ? lines.some((line) => line.getY(entry) != null) : getY(entry) != null;

export interface MetricLine {
    name: string;
    color: string;
    strokeWidth?: number;
    strokeDasharray?: string;
    primary?: boolean;
    getY: (metricsEntry: MetricsEntry) => number | null | undefined;
}
