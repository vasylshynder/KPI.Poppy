import time
from poppy_humanoid import PoppyHumanoid

poppy = PoppyHumanoid(simulator='vrep', scene='keep-existing')
print([m.name for m in poppy.motors])








# стан між кадрами
_left_since = None      # коли вперше побачили ліву руку
_last_cmd = None        # остання позиція, надіслана Poppy

def set_head(pos):
    """Надсилає команду, лише якщо позиція змінилась."""
    global _last_cmd
    if pos != _last_cmd:
        poppy.head_z.goal_position = pos
        _last_cmd = pos

def on_hand_data(hands_data):
    global _left_since
    now = time.time()
    if hands_data["label"] == "Left":
        if _left_since is None:
            _left_since = now                 # почали відлік, нічого не чекаємо
        elif now - _left_since >= 1.0:        # ліва рука тримається вже 1 с
            set_head(30)
    else:
        _left_since = None
        set_head(0)

