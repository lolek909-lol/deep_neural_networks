import torch
import torch.nn as nn


class LSTM_mTrans_MLP(nn.Module):
    def __init__(self, seq_len=60, feature_dim=1):
        super().__init__()

        # --- LSTM block ---
        self.lstm1 = nn.LSTM(input_size=feature_dim, hidden_size=60, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=60, hidden_size=60, batch_first=True)
        self.dropout_lstm = nn.Dropout(0.1)

        # --- mTrans block ---
        self.norm1 = nn.LayerNorm(feature_dim, eps=1e-6)
        self.mha = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=1, dropout=0.15, batch_first=True
        )
        self.dropout_mha = nn.Dropout(0.15)
        self.norm2 = nn.LayerNorm(feature_dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, 5),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(5, feature_dim),
        )

        # --- MLP block ---
        self.dropout_mlp = nn.Dropout(0.10)
        self.fc1 = nn.Linear(seq_len, 30)
        self.fc2 = nn.Linear(30, 1)

    def forward(self, x):
        # LSTM
        out, _ = self.lstm1(x)                   # (B, 60, 60)
        out, _ = self.lstm2(out)                  # FIX Bug 1: full sequence output (B, 60, 60)
        lstm_out = out[:, -1, :]                  # take last timestep → (B, 60)
        lstm_out = lstm_out.unsqueeze(-1)         # (B, 60, 1)
        lstm_out = self.dropout_lstm(lstm_out)

        # mTrans
        norm1_out = self.norm1(lstm_out)
        attn_out, _ = self.mha(norm1_out, norm1_out, norm1_out)  # FIX: no projections
        mha_out = self.dropout_mha(attn_out)
        res1_out = mha_out + lstm_out             # residual 1

        norm2_out = self.norm2(res1_out)
        ffn_out = self.ffn(norm2_out)
        res2_out = ffn_out + res1_out             # residual 2

        # GlobalAvgPool (channels_first): average over spatial dim
        pooled = res2_out.mean(dim=-1)            # (B, 60)  — explicit mean, not squeeze

        mlp_in = self.dropout_mlp(pooled)
        out = torch.relu(self.fc1(mlp_in))
        out = self.fc2(out)
        return out


import torch
import torch.nn as nn
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. Pobieranie i Preprocessing Danych
# ==========================================
def fetch_and_prepare_data(ticker="BTC-USD", seq_len=60, train_ratio=0.8):
    print(f"Pobieranie danych dla {ticker}...")
    # Pobieramy dane z Yahoo Finance.
    # Przykładowy zakres z publikacji dla Bitcoin to 2012-01-06 do 2020-01-23[cite: 466, 470].
    data = yf.download(ticker, start="2012-01-06", end="2020-01-23")

    # Wyciągamy tylko ceny zamknięcia
    close_prices = data['Close'].values.reshape(-1, 1)

    # Podział na zbiór treningowy i testowy (np. 80:20) [cite: 467, 470]
    train_size = int(len(close_prices) * train_ratio)
    train_data_raw = close_prices[:train_size]
    test_data_raw = close_prices[train_size:]

    # Normalizacja Min-Max do przedziału [0, 1][cite: 485].
    # Ważne: fitujemy skaler TYLKO na danych treningowych, aby uniknąć wycieku danych!
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_data_raw)
    test_scaled = scaler.transform(test_data_raw)

    return train_scaled, test_scaled, scaler


# ==========================================
# 2. Generowanie Sekwencji (Sliding Window)
# ==========================================
def create_sequences(data, seq_len=60):
    X, y = [], []
    # Przesuwamy okno o długości seq_len i pobieramy następny punkt jako target
    for i in range(len(data) - seq_len):
        X.append(data[i: i + seq_len])
        y.append(data[i + seq_len])

    # Zwracamy tensory o kształtach: X -> (N, 60, 1), y -> (N, 1)
    return torch.tensor(np.array(X), dtype=torch.float32), \
        torch.tensor(np.array(y), dtype=torch.float32)


# ==========================================
# 3. Pętla Ucząca
# ==========================================
def train_model(model, train_loader, test_loader, epochs=20, lr=0.001, device='cpu'):
    # Optymalizator Adam [cite: 368] z learning rate 0.001 [cite: 367]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Funkcja straty to Błąd Średniokwadratowy (MSE) [cite: 368]
    criterion = nn.MSELoss()

    print(f"Rozpoczęcie treningu na urządzeniu: {device}")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # Czyszczenie gradientów
            optimizer.zero_grad()

            # Forward pass
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            # Backward pass i aktualizacja wag
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # --- Walidacja (na zbiorze testowym) ---
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X_test, y_test in test_loader:
                X_test, y_test = X_test.to(device), y_test.to(device)
                test_preds = model(X_test)
                loss = criterion(test_preds, y_test)
                test_loss += loss.item()

        avg_test_loss = test_loss / len(test_loader)

        print(f"Epoch [{epoch + 1}/{epochs}] | Train MSE: {avg_train_loss:.6f} | Test MSE: {avg_test_loss:.6f}")


import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_and_visualize(model, test_loader, scaler, device='cpu'):
    """
    Funkcja walidująca model po zakończeniu treningu.
    Oblicza metryki (RMSE, MAE, MAPE, R2) i rysuje wykres predykcji.
    """
    model.eval()
    predictions = []
    actuals = []

    print("\nTrwa generowanie predykcji na zbiorze testowym...")
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)

            # Predykcja
            preds = model(X_batch)

            # Zbieranie wyników (przenosimy na CPU i konwertujemy do numpy)
            predictions.append(preds.cpu().numpy())
            actuals.append(y_batch.numpy())

    # Łączenie paczek w jednowymiarowe tablice
    predictions = np.vstack(predictions)
    actuals = np.vstack(actuals)

    # KRYTYCZNY KROK: Odwrócenie normalizacji Min-Max
    # Model zwraca ułamki, musimy wrócić do realnych cen w USD
    predictions_real = scaler.inverse_transform(predictions)
    actuals_real = scaler.inverse_transform(actuals)

    # Obliczanie metryk błędów
    mse = mean_squared_error(actuals_real, predictions_real)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actuals_real, predictions_real)

    # MAPE (Mean Absolute Percentage Error) - uwaga na dzielenie przez zero
    # Dodajemy mały epsilon, żeby uniknąć błędu w skrajnych przypadkach
    mape = np.mean(np.abs((actuals_real - predictions_real) / (actuals_real + 1e-8))) * 100
    r2 = r2_score(actuals_real, predictions_real)

    print("-" * 40)
    print("WYNIKI EWALUACJI NA ZBIORZE TESTOWYM:")
    print(f"MSE:   {mse:.4f}")
    print(f"RMSE:  {rmse:.4f} USD")
    print(f"MAE:   {mae:.4f} USD")
    print(f"MAPE:  {mape:.4f} %")
    print(f"R2:    {r2:.4f}")
    print("-" * 40)

    # Wizualizacja (podobna do tych z publikacji)
    plt.figure(figsize=(14, 6))
    plt.plot(actuals_real, label="Prawdziwa cena (Test)", color='blue', alpha=0.7)
    plt.plot(predictions_real, label="Predykcja modelu", color='orange', alpha=0.8, linestyle='--')

    plt.title("Wizualizacja Predykcji LSTM-mTrans-MLP vs Prawdziwa Cena")
    plt.xlabel("Czas (Kroki/Dni)")
    plt.ylabel("Cena zamknięcia (USD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ==========================================
# 4. Główne wywołanie skryptu
# ==========================================
if __name__ == "__main__":
    # Konfiguracja
    SEQ_LEN = 60
    BATCH_SIZE = 1  # Jednostkowy rozmiar batcha opisany w publikacji
    EPOCHS = 30  # Publikacja użyła 12 epok dla Bitcoina [cite: 371, 628]
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pobranie i przygotowanie danych
    train_data, test_data, scaler = fetch_and_prepare_data(ticker="BTC-USD", seq_len=SEQ_LEN)

    # 2. Utworzenie sekwencji
    X_train, y_train = create_sequences(train_data, seq_len=SEQ_LEN)
    X_test, y_test = create_sequences(test_data, seq_len=SEQ_LEN)

    # 3. Utworzenie DataLoaderów
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Inicjalizacja modelu
    # Zakładam, że masz zaimportowaną/zdefiniowaną klasę LSTM_mTrans_MLP
    model = LSTM_mTrans_MLP(seq_len=SEQ_LEN, feature_dim=1).to(DEVICE)

    # 5. Uruchomienie pętli uczącej
    train_model(model, train_loader, test_loader, epochs=EPOCHS, lr=0.001, device=DEVICE)

    # 6. Walidacja
    evaluate_and_visualize(model, test_loader, scaler, device=DEVICE)
