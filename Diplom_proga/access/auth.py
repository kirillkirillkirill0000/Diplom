"""
Модуль авторизации дежурного оператора (проверка ФИО), администратора (доступ к логам)
и очистки устаревших технических логов.
"""

import hmac
import logging
import os
import re
from datetime import datetime, timedelta
from werkzeug.security import check_password_hash
import config

logger = logging.getLogger(__name__)

# Слово ФИО: минимум 2 буквы (кириллица или латиница), допускается одиночный дефис внутри
_WORD_RE = re.compile(r"^[А-ЯЁІЎа-яёіўA-Za-z]{2,}(?:-[А-ЯЁІЎа-яёіўA-Za-z]{2,})?$")
_LOG_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\b")


def validate_operator_fio(raw_fio: str) -> tuple[bool, str, str]:
    """
    Проверяет корректность ввода Фамилии Имени Отчества дежурного оператора.
    Требования:
      - ровно 3 слова (Фамилия Имя Отчество)
      - только буквы (кириллица/латиница, допускается дефис в двойной фамилии)
      - без цифр, спецсимволов и сокращений из 1 буквы
    Возвращает (is_valid, normalized_fio, error_message).
    """
    if not raw_fio or not isinstance(raw_fio, str):
        return False, "", "Введите Фамилию Имя Отчество (3 слова)"

    parts = [p for p in raw_fio.strip().split() if p]
    if len(parts) != 3:
        return (
            False,
            "",
            f"Необходимо указать ровно 3 слова: Фамилия Имя Отчество (введено: {len(parts)})",
        )

    normalized_parts: list[str] = []
    for part in parts:
        if not _WORD_RE.match(part):
            return (
                False,
                "",
                f"Недопустимое слово '{part}': используйте только буквы (минимум 2 символа, без цифр и знаков)",
            )
        # Сохраняем регистр каждой части через дефис (например, Иванова-Петрова)
        sub_parts = [sp[0].upper() + sp[1:].lower() for sp in part.split("-")]
        normalized_parts.append("-".join(sub_parts))

    return True, " ".join(normalized_parts), ""


def verify_admin_credentials(username: str, password: str) -> bool:
    """Проверяет логин и пароль администратора для доступа к логам и аудиту."""
    if not username or not password:
        return False
    expected_user = getattr(config, "ADMIN_USERNAME", "admin")
    expected_hash = getattr(config, "ADMIN_PASSWORD_HASH", "")
    user_ok = hmac.compare_digest(username.strip(), expected_user)
    if not user_ok or not expected_hash:
        return False
    return check_password_hash(expected_hash, password)


def cleanup_old_logs(log_file: str = None, retention_days: int = None) -> int:
    """
    Удаляет технические логи старше retention_days дней (минимум 7 дней).
    Очищает как ротированные файлы (system.log.YYYY-MM-DD), так и старые строки
    внутри основного system.log. Журнал проездов в SQLite при этом сохраняется постоянно.
    Возвращает количество удалённых/очищенных записей и файлов.
    """
    target = log_file or config.LOG_FILE
    days = max(7, int(retention_days if retention_days is not None else getattr(config, "LOG_RETENTION_DAYS", 14)))
    cutoff = datetime.now() - timedelta(days=days)
    cutoff_date_str = cutoff.strftime("%Y-%m-%d")
    removed_count = 0

    log_dir = os.path.dirname(target) or "."
    base_name = os.path.basename(target)

    # 1. Удаляем старые ротированные файлы вида system.log.2026-11-01
    if os.path.isdir(log_dir):
        for fname in os.listdir(log_dir):
            if fname.startswith(base_name + "."):
                full_p = os.path.join(log_dir, fname)
                suffix = fname[len(base_name) + 1:]
                try:
                    is_old_by_name = len(suffix) == 10 and suffix[:4].isdigit() and suffix < cutoff_date_str
                    mtime = datetime.fromtimestamp(os.path.getmtime(full_p))
                    if is_old_by_name or mtime < cutoff:
                        os.remove(full_p)
                        removed_count += 1
                except OSError:
                    pass

    # 2. Подрезаем устаревшие строки внутри текущего system.log
    if os.path.exists(target):
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

            kept: list[str] = []
            keep_current_block = True
            dropped_lines = 0

            for line in lines:
                m = _LOG_DATE_RE.match(line)
                if m:
                    keep_current_block = m.group(1) >= cutoff_date_str
                if keep_current_block:
                    kept.append(line)
                else:
                    dropped_lines += 1

            if dropped_lines > 0:
                with open(target, "w", encoding="utf-8") as f:
                    f.writelines(kept)
                removed_count += dropped_lines
        except OSError as e:
            logger.debug(f"Не удалось очистить старые строки лога: {e}")

    return removed_count
