import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1. Завантажити початкові дані [cite: 4]
# Початкові дані для Варіанту 5 [cite: 75, 76, 77, 78, 79, 80, 81, 82, 83]
X_data = np.linspace(-1, 1, 101, dtype=np.float32)
num_coef = 3
coef = [-10, 2, 3]

y_data = np.zeros_like(X_data)
for i in range(num_coef):
    y_data += coef[i] * np.power(X_data, i)
y_data += np.random.randn(*X_data.shape).astype(np.float32) * 1.5

# Зміна форми для сумісності з TensorFlow (додаємо вісь)
X_data = X_data.reshape(-1, 1)
y_data = y_data.reshape(-1, 1)

# Розбиття на навчальний та перевірочний набори [cite: 29]
X_train, X_val, y_train, y_val = train_test_split(X_data, y_data, test_size=0.2, random_state=42)

# 2. Представити дані графічно [cite: 5]
plt.scatter(X_data, y_data, label='Початкові дані', color='blue', alpha=0.6)
plt.title('Графічне представлення початкових даних')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()

# Використання tf.data API
batch_size = 16 # Розмір міні-пакета [cite: 27]
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(100).batch(batch_size)
val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)

# 5. Реалізувати функцію, яка задає модель (поліноміальну регресію)
class PolynomialRegressionModel(tf.keras.Model):
    def __init__(self):
        super(PolynomialRegressionModel, self).__init__()
        # 4. Ініціалізувати вектор параметрів (w0, w1, w2 для поліному 2-го степеня)
        # Використовуємо add_weight, щоб Keras точно бачив ці змінні для навчання
        self.w = self.add_weight(
            shape=(3, 1),
            initializer='random_normal',
            trainable=True,
            name='weights'
        )

    def call(self, x):
        # Формуємо матрицю ознак: [1, x, x^2]
        x_poly = tf.concat([tf.ones_like(x), x, tf.square(x)], axis=1)
        return tf.matmul(x_poly, self.w)

# 6. Задати функцію втрат: MSE з регуляризацією за нормою L1
def mse_l1_loss(y_true, y_pred, weights, l1_lambda):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    l1_penalty = l1_lambda * tf.reduce_sum(tf.abs(weights))
    return mse + l1_penalty

# 3. Ініціалізувати параметри [cite: 6]
learning_rate = 0.05
epochs = 100
l1_lambda = 0.1 # параметр регуляризації [cite: 6]

model = PolynomialRegressionModel()
# Алгоритм градієнтного спуску 
optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)

# 10. Налаштування збереження контрольних точок [cite: 25, 26]
checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
checkpoint_manager = tf.train.CheckpointManager(checkpoint, directory='./tf_ckpts', max_to_keep=3)

# Відновлення останньої контрольної точки, якщо вона існує [cite: 26]
if checkpoint_manager.latest_checkpoint:
    checkpoint.restore(checkpoint_manager.latest_checkpoint)
    print(f"Відновлено з контрольної точки: {checkpoint_manager.latest_checkpoint}")

# Декоратор для оптимізації графу обчислень
@tf.function
def train_step(x_batch, y_batch):
    with tf.GradientTape() as tape:
        predictions = model(x_batch)
        loss = mse_l1_loss(y_batch, predictions, model.w, l1_lambda)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

@tf.function
def val_step(x_batch, y_batch):
    predictions = model(x_batch)
    loss = mse_l1_loss(y_batch, predictions, model.w, l1_lambda)
    return loss

# Списки для збереження історії втрат для кривої навчання
train_losses = []
val_losses = []

print("Початок навчання...")
# 8. Виконати навчання моделі [cite: 22]
for epoch in range(1, epochs + 1):
    epoch_train_loss = tf.keras.metrics.Mean()
    epoch_val_loss = tf.keras.metrics.Mean()

    # Тренування на міні-пакетах
    for x_batch, y_batch in train_dataset:
        loss = train_step(x_batch, y_batch)
        epoch_train_loss(loss)
        
    # Валідація
    for x_batch_val, y_batch_val in val_dataset:
        v_loss = val_step(x_batch_val, y_batch_val)
        epoch_val_loss(v_loss)

    train_losses.append(epoch_train_loss.result().numpy())
    val_losses.append(epoch_val_loss.result().numpy())

    # 9. Виводити значення функції втрат через кожні 10 епох [cite: 23]
    if epoch % 10 == 0:
        print(f"Епоха {epoch:3d} | Train Loss: {epoch_train_loss.result():.4f} | Val Loss: {epoch_val_loss.result():.4f}")
        
    # 10. Зберегти контрольні точки через регулярні інтервали під час навчання [cite: 25]
    if epoch % 20 == 0:
        checkpoint_manager.save()

# Збереження результуючої моделі в кінці навчання [cite: 25]
checkpoint_manager.save()
print("Навчання завершено та модель збережено!")

# 11. Подивитися на форму кривої навчання [cite: 27]
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss', linestyle='--')
plt.title('Крива навчання (Learning Curve)')
plt.xlabel('Епохи')
plt.ylabel('Функція втрат (MSE + L1)')
plt.legend()
plt.grid(True)
plt.show()

# 13. Побудувати графік з початковими даними та лінією регресії [cite: 30]
# Генеруємо точки для плавної кривої регресії
x_plot = np.linspace(-1, 1, 200).reshape(-1, 1).astype(np.float32)
y_plot_pred = model(x_plot).numpy()

plt.figure(figsize=(10, 6))
plt.scatter(X_data, y_data, label='Початкові дані', color='blue', alpha=0.5)
plt.plot(x_plot, y_plot_pred, label='Лінія поліноміальної регресії', color='red', linewidth=3)
plt.title('Результат поліноміальної регресії')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()

print("Знайдені параметри (ваги):")
print(model.w.numpy().flatten())
print("Справжні параметри (згідно варіанту): [-10, 2, 3]")

# 12. Дослідити різні значення параметра регуляризації 
lambda_values = [0.0, 0.01, 0.1, 1.0, 10.0]
best_lambda = None
best_val_loss = float('inf')

print("\n--- Дослідження параметра регуляризації L1 ---")
for l1 in lambda_values:
    # Переініціалізація моделі та оптимізатора
    test_model = PolynomialRegressionModel()
    test_opt = tf.keras.optimizers.SGD(learning_rate=0.05)
    
    @tf.function
    def test_train_step(x_b, y_b):
        with tf.GradientTape() as tape:
            preds = test_model(x_b)
            loss = mse_l1_loss(y_b, preds, test_model.w, l1)
        grads = tape.gradient(loss, test_model.trainable_variables)
        test_opt.apply_gradients(zip(grads, test_model.trainable_variables))
        
    # Швидке навчання для оцінки
    for epoch in range(50): 
        for x_b, y_b in train_dataset:
            test_train_step(x_b, y_b)
            
    # Перевірка на валідаційному наборі
    val_loss_metric = tf.keras.metrics.Mean()
    for x_b, y_b in val_dataset:
        preds = test_model(x_b)
        v_loss = mse_l1_loss(y_b, preds, test_model.w, l1)
        val_loss_metric(v_loss)
        
    final_val_loss = val_loss_metric.result().numpy()
    print(f"Lambda L1: {l1:5.2f} | Validation Loss: {final_val_loss:.4f}")
    
    if final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
        best_lambda = l1

print(f"\nНайкраще значення параметра регуляризації: {best_lambda}")