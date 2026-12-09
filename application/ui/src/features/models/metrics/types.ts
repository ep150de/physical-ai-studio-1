export interface MetricsEntry {
    epoch: number | null;
    step: number;
    train_loss: number | null | undefined;
    'lr-AdamW': number | null | undefined;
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
}
