"""
Конфигурация системы контроля проезда транспортных средств.
Все параметры настраиваются локально.
"""

import os
import sys

# Поддержка запуска как из исходников, так и из собранного .exe (PyInstaller)
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
    RESOURCE_DIR = getattr(sys, "_MEIPASS", BASE_DIR)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RESOURCE_DIR = BASE_DIR

# ===== Видеоисточник =====
# Режим: "CAMERA" — USB-камера / встроенная камера ноутбука, "VIDEO_FILE" — видеофайл
VIDEO_SOURCE_MODE = "CAMERA"

# Параметры для режима CAMERA
CAMERA_INDEX = 1  # 0 = встроенная камера ноутбука, 1 = внешняя USB-камера
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Путь к видеофайлу для режима VIDEO_FILE
VIDEO_FILE_PATH = os.path.join(BASE_DIR, "data", "videos", "test.mp4")

# ===== Детекция номерных знаков =====
# Базовые пределы размеров (адаптивно масштабируются под размер кадра в детекторе)
PLATE_MIN_WIDTH = 60
PLATE_MAX_WIDTH = 600
PLATE_MIN_HEIGHT = 15
PLATE_MAX_HEIGHT = 150
PLATE_MIN_ASPECT_RATIO = 2.2
PLATE_MAX_ASPECT_RATIO = 6.8
PLATE_TWO_LINE_MIN_ASPECT = 1.3  # Для двухстрочных номеров (грузовые, автобусы, прицепы)

# ===== Предобработка изображения =====
PREPROCESS_GAUSSIAN_BLUR_SIZE = 5
PREPROCESS_ADAPTIVE_BLOCK_SIZE = 19
PREPROCESS_ADAPTIVE_C = 9
PREPROCESS_DILATE_ITERATIONS = 2
PREPROCESS_ERODE_ITERATIONS = 1

# ===== OCR Tesseract =====
def _find_tesseract_cmd() -> str:
    candidates = [
        os.path.join(BASE_DIR, "Tesseract-OCR", "tesseract.exe"),
        os.path.join(RESOURCE_DIR, "Tesseract-OCR", "tesseract.exe"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return "tesseract"


TESSERACT_CMD = _find_tesseract_cmd()
TESSERACT_LANG = "eng"
TESSERACT_PSM = 7  # Одна строка текста
TESSERACT_OEM = 3  # Default + LSTM
OCR_CONFIDENCE_THRESHOLD = 30
OCR_MULTIPLE_ATTEMPTS = 5  # Количество попыток OCR с разной предобработкой

# ===== Белорусские номерные знаки (СТБ 914-99) =====
# Поддерживаемые типы знаков (внутренний формат без пробелов и дефисов):
#   PASSENGER — легковые и стандартные:     1234АВ7  (DDDD LL R)
#   EV        — электромобили (зелёные):    Е123АВ7  (E DDD LL R)
#   TRUCK_BUS — грузовые и автобусы:        АВ12347  (LL DDDD R)
#   TRAILER   — прицепы и полуприцепы:      А1234В7  (L DDDD L R)
#   TAXI      — такси (жёлтый фон):         7ТАХ1234 (R TAX DDDD)
PLATE_LENGTH = 7
PLATE_DIGIT_POSITIONS = [0, 1, 2, 3, 6]  # Базовые позиции цифр для стандартного типа
PLATE_LETTER_POSITIONS = [4, 5]           # Базовые позиции букв для стандартного типа

PLATE_TYPE_LABELS = {
    "PASSENGER": "Легковой / стандартный",
    "EV": "Электромобиль",
    "TRUCK_BUS": "Грузовой / автобус",
    "TRAILER": "Прицеп / полуприцеп",
    "TAXI": "Такси",
}

PLATE_TEMPLATES = [
    {"type": "PASSENGER", "pattern": ("D", "D", "D", "D", "L", "L", "R"), "priority": 0},
    {"type": "EV",        "pattern": ("E", "D", "D", "D", "L", "L", "R"), "priority": 1},
    {"type": "TRUCK_BUS", "pattern": ("L", "L", "D", "D", "D", "D", "R"), "priority": 2},
    {"type": "TRAILER",   "pattern": ("L", "D", "D", "D", "D", "L", "R"), "priority": 3},
    {"type": "TAXI",      "pattern": ("R_TAXI", "T", "A", "X", "D", "D", "D", "D"), "priority": 4},
]

# Допустимые буквы в белорусских номерах
PLATE_ALLOWED_LETTERS = set("АВЕІКМНОРСТХ")
# Латинские эквиваленты для маппинга OCR-ошибок
PLATE_LATIN_TO_CYRILLIC = {
    'A': 'А', 'B': 'В', 'E': 'Е', 'I': 'І', 'K': 'К',
    'M': 'М', 'H': 'Н', 'O': 'О', 'P': 'Р', 'C': 'С',
    'T': 'Т', 'X': 'Х',
}
# Обратный маппинг (для позиций букв: если OCR видит цифру, пробуем заменить)
PLATE_DIGIT_TO_LETTER = {
    '0': 'О', '1': 'І', '2': 'З', '3': '3', '4': '4',
    '5': '5', '6': '6', '7': '7', '8': 'В', '9': '9',
}
# Маппинг для позиций цифр (если OCR видит букву, пробуем заменить)
PLATE_LETTER_TO_DIGIT = {
    'О': '0', 'о': '0', 'Q': '0', 'D': '0',
    'І': '1', 'I': '1', 'l': '1', '|': '1', 'L': '1', 'J': '1',
    'З': '2', 'Z': '2', 'z': '2',
    'Б': '3',
    'Ч': '4',
    'S': '5', 's': '5',
    'б': '6', 'G': '6',
    'Т': '7', 'T': '7',
    'В': '8', 'B': '8',
    'Д': '9', 'g': '9',
}

# Региональные коды Беларуси
PLATE_REGION_CODES = {0, 1, 2, 3, 4, 5, 6, 7, 8}
PLATE_TAXI_REGION_CODES = {1, 2, 3, 4, 5, 6, 7}
PLATE_REGION_NAMES = {
    0: "Специальные категории",
    1: "Брестская область",
    2: "Витебская область",
    3: "Гомельская область",
    4: "Гродненская область",
    5: "Минская область",
    6: "Могилёвская область",
    7: "Минск",
    8: "Минск",
}

# ===== Группировка похожих результатов (Блок 13) =====
SIMILARITY_THRESHOLD = 75  # Порог схожести для группировки (RapidFuzz, %)

# ===== Оценка гипотезы — весовые коэффициенты (Блок 14) =====
# S = w1*F + w2*C + w3*V + w4*Q
# F — частота появления, C — средняя OCR confidence,
# V — временная стабильность, Q — качество изображения
W_FREQUENCY = 0.30
W_CONFIDENCE = 0.30
W_STABILITY = 0.25
W_QUALITY = 0.15

# ===== Временная стабилизация (Блок 15) =====
STABILIZATION_WINDOW_SEC = 3.0   # Окно сбора наблюдений (секунды)
MIN_CONFIRMATION_COUNT = 3       # Минимум подтверждений для принятия решения
MIN_SCORE = 55.0                 # Минимальный итоговый score (шкала 0-100)
MIN_CONSENSUS_RATIO = 0.60       # Минимальная доля доминирующей гипотезы в группе (против ничьих)
FAST_TRACK_CONFIDENCE = 82.0     # Порог уверенности для быстрого подтверждения за >= 2 кадра

# ===== Неуверенное распознавание (Блок 37) =====
# Если лучший score ниже этого порога — номер считается неуверенным
UNCERTAIN_SCORE_THRESHOLD = 45.0
# Максимальное время ожидания подтверждения (секунды)
MAX_RECOGNITION_WAIT_SEC = 8.0

# ===== Защита от дублирования (Блок 17) =====
DUPLICATE_COOLDOWN_SEC = 10.0  # Блокировка повторного события на 10 секунд

# ===== Режим КПП и учёт времени на территории =====
TERRITORY_TRACKING_ENABLED = True  # Автоматический учёт въезда/выезда и времени на территории

# Типы допуска ТС в базе данных
ACCESS_TYPE_PERMANENT = "PERMANENT"  # Постоянный — автоматический пропуск
ACCESS_TYPE_TEMPORARY = "TEMPORARY"  # Временный — запрос подтверждения у дежурного
ACCESS_TYPE_LABELS = {
    ACCESS_TYPE_PERMANENT: "Постоянный (автопропуск)",
    ACCESS_TYPE_TEMPORARY: "Временный (с подтверждением)",
}

# ===== Бессрочные разрешения (Блок 21) =====
# Если True — отсутствие valid_until означает бессрочное разрешение
PERPETUAL_ACCESS_IF_NO_DATES = True

# ===== Трекинг (Блок 28) =====
TRACKER_IOU_THRESHOLD = 0.3
TRACKER_MAX_DISAPPEARED_FRAMES = 30

# ===== Направление (Блок 29) =====
# Позиция виртуальной линии (доля высоты кадра, 0.0-1.0)
DIRECTION_LINE_RATIO = 0.5
# Если True — определяем направление, иначе UNKNOWN
DIRECTION_ENABLED = True

# ===== Режим отладки (Блок 30) =====
DEBUG_MODE = False  # Включить наложение отладочной информации

# ===== Производительность =====
FRAME_SKIP = 1  # Обрабатывать каждый кадр (OCR запускается только при детекции номера)

# ===== База данных =====
DATABASE_PATH = os.path.join(BASE_DIR, "journal.db")

# ===== Сохранение изображений =====
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
VIDEOS_DIR = os.path.join(BASE_DIR, "data", "videos")

# ===== Веб-интерфейс =====
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
WEB_DEBUG = False

# ===== Логирование и очистка технических логов =====
# Технический лог (system.log) хранится LOG_RETENTION_DAYS дней (>= 7 дней),
# а журнал проездов (passages в SQLite) хранится постоянно.
LOG_LEVEL = "INFO"
LOG_FILE = os.path.join(BASE_DIR, "system.log")
LOG_RETENTION_DAYS = 14

# ===== Авторизация администратора (доступ к логам и аудиту) =====
ADMIN_USERNAME = "admin"
# Пароль по умолчанию: admin123 (PBKDF2-SHA256)
ADMIN_PASSWORD_HASH = "pbkdf2:sha256:600000$kzrdxqhsTJFjIP80$7ca239b77bb7189c76c37921178209a34db0fead6a09daefa0fd51b50cb04c84"