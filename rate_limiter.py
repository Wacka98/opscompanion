import time


def is_tpd_error(e: Exception) -> bool:
    """Distinguish daily quota exhaustion (unrecoverable this session)
    from per-minute rate limiting (recoverable by waiting)."""
    msg = str(e).lower()
    return "tokens per day" in msg or "(tpd)" in msg


def is_request_too_large_error(e: Exception) -> bool:
    """A 413 / 'request too large' error means THIS SPECIFIC request
    exceeds the TPM ceiling outright — no amount of waiting, and no
    key swap, fixes it. The payload itself must shrink. Callers should
    not retry (on the same key or a different one) without first
    reducing the message size."""
    msg = str(e).lower()
    return "request too large" in msg or "413" in msg


class RateLimiter:
    """Tracks TPM budget for the active API key and handles TPD failover
    to a secondary key. One instance = one independent rate-limit context,
    so tests or multiple graph instances don't silently share/corrupt state."""

    def __init__(self, primary_key: str | None, secondary_key: str | None):
        self.tpm_budget_used = 0
        self.tpm_window_start = time.time()
        self.active_key = primary_key
        self._secondary_key = secondary_key

    def maybe_reset_window(self):
        if time.time() - self.tpm_window_start > 60:
            self.tpm_budget_used = 0
            self.tpm_window_start = time.time()

    def wait_if_over_budget(self, estimated_call_tokens: int, threshold: int = 7500):
        if self.tpm_budget_used + estimated_call_tokens > threshold:
            wait = 60 - (time.time() - self.tpm_window_start)
            if wait > 0:
                print(
                    f"Approaching TPM budget — running total {self.tpm_budget_used}, "
                    f"estimated next call {estimated_call_tokens} — waiting {wait:.1f}s for reset..."
                )
                time.sleep(wait)
            self.tpm_budget_used = 0
            self.tpm_window_start = time.time()

    def record_usage(self, response) -> None:
        used = getattr(response, "usage_metadata", {}) or {}
        print(f"[TPM tracker] used {used.get('total_tokens', 0)} tokens this call, "
              f"running total: {self.tpm_budget_used}")
        self.tpm_budget_used += used.get("total_tokens", 0)

    def failover(self) -> bool:
        """Switch to the secondary key on TPD exhaustion. Returns False if
        already on the secondary key or none is configured (caller should
        re-raise the original error in that case). Callers must check
        is_request_too_large_error() BEFORE calling this — a 413 is not
        fixed by a key swap, and retrying one wastes a call and time
        without any chance of succeeding."""
        if self._secondary_key and self.active_key != self._secondary_key:
            print("⚠️  Daily quota exhausted on primary key — switching to secondary key...")
            self.active_key = self._secondary_key
            self.tpm_budget_used = 0
            self.tpm_window_start = time.time()
            return True
        return False