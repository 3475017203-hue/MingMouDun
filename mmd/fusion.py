"""多模态置信度融合 + 滑动窗口平滑 + 三级风险研判 + 防篡改取证日志。"""
import hashlib
import json
import time
from collections import deque

LEVELS = ("低风险", "中风险", "高风险")


class RiskFusion:
    """
    动态权重：w_i = base_i * avail_i * (0.5 + |2p_i - 1|)
      - avail_i：该模态当前是否有效（检测到人脸/有语音/窗口足够长），取值 0~1
      - |2p_i-1|：单模态判决的“确定度”，越果断权重越高
    强证据兜底：任一模态 p_i 极高时，融合结果不低于 gamma * p_i，避免被其他模态“稀释”
    时间平滑：EMA + 迟滞阈值（需连续 k 次越线才升级告警，回落需低于下阈值）
    """

    def __init__(self, base=None, gamma=0.9, alpha=0.35, th=(0.45, 0.75), hyst=0.08, k_up=3):
        self.base = base or {"vis": 1.0, "audio": 1.0, "sync": 0.7}
        self.gamma, self.alpha, self.th, self.hyst, self.k_up = gamma, alpha, th, hyst, k_up
        self.ema = None
        self.level = 0
        self.pending = 0
        self.history = deque(maxlen=600)

    def fuse(self, probs, avail):
        num = den = 0.0
        strong = 0.0
        for k, p in probs.items():
            if p is None:
                continue
            a = avail.get(k, 1.0)
            w = self.base.get(k, 1.0) * a * (0.5 + abs(2 * p - 1))
            num += w * p
            den += w
            if a > 0.5:
                strong = max(strong, self.gamma * p)
        if den == 0:
            return None
        return max(num / den, strong)

    def update(self, probs, avail):
        p = self.fuse(probs, avail)
        if p is None:
            return self.ema, self.level
        self.ema = p if self.ema is None else self.alpha * p + (1 - self.alpha) * self.ema
        target = 2 if self.ema >= self.th[1] else 1 if self.ema >= self.th[0] else 0
        if target > self.level:
            self.pending += 1
            if self.pending >= self.k_up:
                self.level, self.pending = target, 0
        else:
            self.pending = 0
            # 迟滞回落
            if self.level == 2 and self.ema < self.th[1] - self.hyst:
                self.level = 1 if self.ema >= self.th[0] else 0
            elif self.level == 1 and self.ema < self.th[0] - self.hyst:
                self.level = 0
        self.history.append((time.time(), p, self.ema, self.level))
        return self.ema, self.level


class EvidenceLog:
    """哈希链式取证日志：每条记录包含上一条的 SHA-256，任意篡改都会破坏链。"""

    def __init__(self, path):
        self.path = path
        self.prev = "0" * 64

    def append(self, record):
        record = dict(record, ts=time.strftime("%Y-%m-%d %H:%M:%S"), prev=self.prev)
        s = json.dumps(record, ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(s.encode("utf-8")).hexdigest()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"rec": record, "hash": h}, ensure_ascii=False) + "\n")
        self.prev = h
        return h

    @staticmethod
    def verify(path):
        prev = "0" * 64
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                o = json.loads(line)
                if o["rec"]["prev"] != prev:
                    return False, i
                s = json.dumps(o["rec"], ensure_ascii=False, sort_keys=True)
                if hashlib.sha256(s.encode("utf-8")).hexdigest() != o["hash"]:
                    return False, i
                prev = o["hash"]
        return True, -1
