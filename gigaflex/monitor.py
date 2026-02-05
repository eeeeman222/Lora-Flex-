from typing import Dict, List, Optional

from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl

from .audit import AuditLogger


class TrainingMonitorCallback(TrainerCallback):
    def __init__(self, audit: AuditLogger, total_steps: Optional[int] = None, stop_event=None) -> None:
        self.audit = audit
        self.history: List[Dict] = []
        self.total_steps = total_steps
        self.stop_event = stop_event
        self.bad_metric_logged = False

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs) -> None:
        self.audit.info("training_started", {"output_dir": str(args.output_dir)})

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs) -> None:
        if not logs:
            return
        entry = {"step": state.global_step}
        entry.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
        if self.total_steps:
            entry["total_steps"] = self.total_steps
            entry["progress"] = min(1.0, entry["step"] / max(1, self.total_steps))
        self.history.append(entry)
        self.audit.info("training_log", entry)
        # simple heuristic: flag if loss is very high or not improving early
        loss = logs.get("loss") or logs.get("eval_loss")
        if loss is not None and not self.bad_metric_logged:
            if loss > 5.0 and state.global_step > 0:
                self.audit.info("training_metric_warning", {"step": state.global_step, "loss": float(loss), "message": "Высокий loss, проверьте данные/гиперпараметры"})
                self.bad_metric_logged = True

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs) -> None:
        if self.stop_event and getattr(self.stop_event, "is_set", lambda: False)():
            self.audit.info("training_stop_requested", {"step": state.global_step})
            # немедленная остановка
            raise KeyboardInterrupt("Training stop requested")

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs) -> None:
        self.audit.info(
            "training_finished",
            {"steps": state.global_step, "best_metric": getattr(state, "best_metric", None)},
        )

    def plotly_figure(self):
        try:
            import plotly.graph_objects as go
        except Exception:
            return None
        if not self.history:
            return None
        steps = [h["step"] for h in self.history if "loss" in h]
        losses = [h["loss"] for h in self.history if "loss" in h]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=steps, y=losses, mode="lines+markers", name="loss"))
        fig.update_layout(title="Training loss", xaxis_title="step", yaxis_title="loss")
        return fig

