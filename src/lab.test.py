# Демонстрация работы с файлами, строками и типами данных
file_path = "data/processed.cleveland.data"

with open(file_path, "r") as file:
    lines = file.readlines()

print(f"Всего строк в файле: {len(lines)}")

# Берем первую строку для разбора
first_line = lines[0].strip()
print(f"Исходная строка: {first_line}")

# Разделяем по запятой
values = first_line.split(",")
print(f"Количество признаков: {len(values)}")

# Демонстрация конвертации типов
age_str = values[0] # Это строка
age_int = int(float(age_str)) # Сначала в float (т.к. в файле 63.0), потом в int

print(f"Возраст (строка): {age_str}, тип: {type(age_str)}")
print(f"Возраст (число): {age_int}, тип: {type(age_int)}")

# Проверка на пропуски (в 12-м индексе, что соответствует ca)
ca_value = values[11]
if ca_value == "?":
    print("Обнаружен пропуск в признаке ca")
else:
    print(f"Значение ca: {ca_value}")