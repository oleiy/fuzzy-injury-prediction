import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Funkcje przynależności ---
def trimf(x, a, b, c):
    # Trójkątna funkcja dla wartości średnich (opisuje pojedyncze maksimum w środku zakresu)
    return np.maximum(0,np.minimum((x-a)/(b-a+1e-9),(c-x)/(c-b+1e-9)))

def trapmf(x, a, b, c, d):
    # Trapezowa funkcja dla wartości skrajnych (pozwala na pełną przynależność całego zakresu)
    return np.maximum(0,np.minimum(np.minimum((x-a)/(b-a+1e-9),1),(d-x)/(d-c+1e-9)))

# --- Defuzzyfikacja centroidem ---
def centroid(y, mu):
    if np.sum(mu) == 0: return 0.0
    return np.sum(y * mu) / np.sum(mu)

# --- Przestrzenie zmiennych ---
# Ustawiono 500 punktów w tym zakresie dla płynniejszych wykresów.

# --- Przestrzeń wejściowa ---
x = np.linspace(0, 100, 500)
# --- Przestrzeń wyjściowa ---
y = np.linspace(0, 100, 500)

# --- Zbiory lingwistyczne wejścia ---

# Intensywność
int_niska = trapmf(x, 0, 0, 20, 40)
int_srednia = trimf(x, 25, 50, 75)
int_wysoka = trapmf(x, 60, 80, 100, 100)

# Zmęczenie
zm_male = trapmf(x, 0, 0, 20, 40)
zm_umiarkowane = trimf(x, 25, 50, 75)
zm_duze = trapmf(x, 60, 80, 100, 100)

# --- Zbiory lingwistyczne wyjścia ---
# Ryzyko kontuzji
ryz_male = trapmf(y, 0, 0, 20, 45)
ryz_srednie = trimf(y, 25, 50, 75)
ryz_duze = trapmf(y, 55, 80, 100, 100)


# --- Główna funkcja systemu FIS ---

# Funkcja licząca ryzyko kontuzji na podstawie intensywności treningu i zmęczenia.
def wnioskowanie(intensywnosc, zmeczenie, zwroc_agregacje=False):

    # Zamieniamy wartości ostre z Excela na stopnie przynależności do zbiorów.
    int_niska_wart = float(trapmf(intensywnosc, 0, 0, 20, 40))
    int_srednia_wart = float(trimf(intensywnosc, 25, 50, 75))
    int_wysoka_wart = float(trapmf(intensywnosc, 60, 80, 100, 100))

    zm_male_wart = float(trapmf(zmeczenie, 0, 0, 20, 40))
    zm_umiarkowane_wart = float(trimf(zmeczenie, 25, 50, 75))
    zm_duze_wart = float(trapmf(zmeczenie, 60, 80, 100, 100))

    # --- Reguły i aktywacja ---

    # reguły IF-THEN
    # Operator AND realizujemy jako minimum.
    # Każda alfa to siła aktywacji konkretnej reguły.

    # Reguła1: IF intensywność niska AND zmęczenie małe THEN ryzyko małe
    alfa1 = min(int_niska_wart, zm_male_wart)

    # Reguła2: IF intensywność niska AND zmęczenie umiarkowane THEN ryzyko małe
    alfa2 = min(int_niska_wart, zm_umiarkowane_wart)

    # Reguła3: IF intensywność niska AND zmęczenie duże THEN ryzyko średnie
    alfa3 = min(int_niska_wart, zm_duze_wart)

    # Reguła4: IF intensywność średnia AND zmęczenie małe THEN ryzyko małe
    alfa4 = min(int_srednia_wart, zm_male_wart)

    # Reguła5: IF intensywność średnia AND zmęczenie umiarkowane THEN ryzyko średnie
    alfa5 = min(int_srednia_wart, zm_umiarkowane_wart)

    # Reguła6: IF intensywność średnia AND zmęczenie duże THEN ryzyko duże
    alfa6 = min(int_srednia_wart, zm_duze_wart)

    # Reguła7: IF intensywność wysoka AND zmęczenie małe THEN ryzyko średnie
    alfa7 = min(int_wysoka_wart, zm_male_wart)

    # Reguła8: IF intensywność wysoka AND zmęczenie umiarkowane THEN ryzyko duże
    alfa8 = min(int_wysoka_wart, zm_umiarkowane_wart)

    # Reguła9: IF intensywność wysoka AND zmęczenie duże THEN ryzyko duże
    alfa9 = min(int_wysoka_wart, zm_duze_wart)

    # --- Przycięcie konkluzji ---

    # Wzór: μ'Ck(y) = min(alfa_k, μCk(y))
    # Czyli jeśli reguła aktywowała się np. na poziomie 0.4,
    # to odpowiadający jej zbiór wyjściowy jest przycinany do 0.4.

    r1 = np.minimum(alfa1, ryz_male)
    r2 = np.minimum(alfa2, ryz_male)
    r3 = np.minimum(alfa3, ryz_srednie)
    r4 = np.minimum(alfa4, ryz_male)
    r5 = np.minimum(alfa5, ryz_srednie)
    r6 = np.minimum(alfa6, ryz_duze)
    r7 = np.minimum(alfa7, ryz_srednie)
    r8 = np.minimum(alfa8, ryz_duze)
    r9 = np.minimum(alfa9, ryz_duze)

    # --- Agregacja ---

    # Łączymy wyniki wszystkich reguł operatorem maksimum.
    # To znaczy, że dla każdego punktu wyjścia wybieramy najsilniejszą aktywną regułę.

    agregacja = np.maximum.reduce([r1, r2, r3, r4, r5, r6, r7, r8, r9])

    # --- Defuzzyfikacja ---

    wynik = centroid(y, agregacja)  # wywołanie funkcji centroid

    if zwroc_agregacje:
        return wynik, agregacja

    return wynik

# Funkcja rysująca wykresy funkcji przynależności dla wejść i wyjścia
def rysuj_funkcje_przynaleznosci():
    os.makedirs("wykresy", exist_ok=True)

    plt.figure()
    plt.plot(x, int_niska, label="niska")
    plt.plot(x, int_srednia, label="średnia")
    plt.plot(x, int_wysoka, label="wysoka")
    plt.title("Funkcje przynależności — intensywność treningu")
    plt.xlabel("Intensywność [0–100]")
    plt.ylabel("Stopień przynależności")
    plt.legend()
    plt.grid(True)
    plt.savefig("wykresy/intensywnosc.png", dpi=200)
    plt.show()
    plt.close()

    plt.figure()
    plt.plot(x, zm_male, label="małe")
    plt.plot(x, zm_umiarkowane, label="umiarkowane")
    plt.plot(x, zm_duze, label="duże")
    plt.title("Funkcje przynależności — zmęczenie")
    plt.xlabel("Zmęczenie [0–100]")
    plt.ylabel("Stopień przynależności")
    plt.legend()
    plt.grid(True)
    plt.savefig("wykresy/zmeczenie.png", dpi=200)
    plt.show()
    plt.close()

    plt.figure()
    plt.plot(y, ryz_male, label="małe")
    plt.plot(y, ryz_srednie, label="średnie")
    plt.plot(y, ryz_duze, label="duże")
    plt.title("Funkcje przynależności — ryzyko kontuzji")
    plt.xlabel("Ryzyko [0–100]")
    plt.ylabel("Stopień przynależności")
    plt.legend()
    plt.grid(True)
    plt.savefig("wykresy/ryzyko.png", dpi=200)
    plt.show()
    plt.close()

# Wykres przedstawia, jak zmienia się ryzyko kontuzji, gdy zmienia się intensywność a zmęczenie = 50 (jest stałe)
def analiza_wrazliwosci():
    os.makedirs("wykresy", exist_ok=True)

    zmeczenie_stale = 50
    zakres_intensywnosci = np.linspace(0, 100, 100)
    wyniki = [wnioskowanie(i, zmeczenie_stale) for i in zakres_intensywnosci]

    plt.figure()
    plt.plot(zakres_intensywnosci, wyniki)
    plt.title("Analiza wrażliwości — zmęczenie = 50")
    plt.xlabel("Intensywność treningu")
    plt.ylabel("Ryzyko kontuzji FIS")
    plt.grid(True)
    plt.savefig("wykresy/analiza_wrazliwosci.png", dpi=200)
    plt.show()
    plt.close()

# Wykres przedstawia wpływ intensywności i zmęczenia na wynik
def powierzchnia_wnioskowania():
    os.makedirs("wykresy", exist_ok=True)

    int_vals = np.linspace(0, 100, 30)
    zm_vals = np.linspace(0, 100, 30)
    X, ZM = np.meshgrid(int_vals, zm_vals)
    R = np.zeros_like(X)

    for i in range(len(int_vals)):
        for j in range(len(zm_vals)):
            R[j, i] = wnioskowanie(int_vals[i], zm_vals[j])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, ZM, R)
    ax.set_title("Powierzchnia wnioskowania FIS")
    ax.set_xlabel("Intensywność")
    ax.set_ylabel("Zmęczenie")
    ax.set_zlabel("Ryzyko")
    plt.savefig("wykresy/powierzchnia_wnioskowania.png", dpi=200)
    plt.show()
    plt.close()

# --- Przetwarzanie danych z Excela ---
def przetworz_excel():
    plik = "Dane_mini_projekt.xlsx"
    arkusz = "C4_Ryzyko_kontuzji"

    df = pd.read_excel(plik, sheet_name=arkusz, header=1)

    kol_int = "Intensywność treningu [0–100]"
    kol_zm = "Zmęczenie [0–100]"
    kol_wynik = "Ryzyko FIS (do uzupełnienia)"

    wyniki = []

    for _, row in df.iterrows():
        intens = row[kol_int]
        zmecz = row[kol_zm]

        if pd.isna(intens) or pd.isna(zmecz):
            wyniki.append(np.nan)
        else:
            wynik = wnioskowanie(float(intens), float(zmecz))
            wyniki.append(round(wynik, 2))

    df[kol_wynik] = wyniki

    with pd.ExcelWriter("wyniki_C4_Ryzyko_kontuzji.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=arkusz, index=False)

    print("Zapisano plik: wyniki_C4_Ryzyko_kontuzji.xlsx")
    print(df.head(20))

if __name__ == "__main__":
    rysuj_funkcje_przynaleznosci()
    analiza_wrazliwosci()
    powierzchnia_wnioskowania()
    przetworz_excel()