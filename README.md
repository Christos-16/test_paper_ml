# IoT Dataset Analysis Project

## 📦 Εγκατάσταση

### Βήμα 1: Ενεργοποίηση Virtual Environment

```bash
cd /Volumes/KINGSTON/Project_new_dataset_ml_iot_oct
source .venv/bin/activate
```

### Βήμα 2: Εγκατάσταση Dependencies

```bash
pip install -r requirements.txt
```

Αν δεν υπάρχει το `.venv`, δημιούργησέ το πρώτα:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Εκτέλεση Ανάλυσης

### Γρήγορη Ανάλυση με Sampling (Συνιστάται)

Για το μεγάλο dataset (5.2GB), χρησιμοποίησε sampling για γρήγορα αποτελέσματα:

```bash
python explore_iot_dataset.py \
  --input new_iot_dataset/measurements-23-10-25.csv \
  --output-dir exploration_results \
  --sample 2000000
```

**Εξήγηση παραμέτρων:**
- `--input`: Το αρχείο CSV που θα αναλύσεις
- `--output-dir`: Φάκελος για τα αποτελέσματα
- `--sample 2000000`: Δειγματοληψία 2 εκατομμυρίων γραμμών (γρήγορη ανάλυση)

### Πλήρης Ανάλυση (Χωρίς Sampling) - ΒΕΛΤΙΣΤΟΠΟΙΗΜΕΝΗ

Για να αναλύσεις **ΟΛΟ το dataset** (39.8M γραμμές) χωρίς sampling:

**Αυτόματη εκτέλεση:**
```bash
./run_full_analysis.sh
```

**Ή manual:**
```bash
python explore_iot_dataset_full.py \
  --input new_iot_dataset/measurements-23-10-25.csv \
  --output-dir exploration_results_full
```

**Χαρακτηριστικά:**
- ⏱️ Χρόνος: 15-45 λεπτά (ανάλογα με το σύστημα)
- 💾 RAM: ~2-4GB
- 🔧 Chunked processing (100K rows per chunk)
- 📊 Πλήρη στατιστικά χωρίς sampling bias

## 📊 Τι θα παράγει το script

Μετά την εκτέλεση, θα δημιουργηθεί ο φάκελος `exploration_results/` με:

### 📄 Αρχεία CSV
1. **schema_info.csv** - Πληροφορίες για τα πεδία του dataset
   - Τύποι δεδομένων
   - Missing values
   - Unique values
   - Memory usage

2. **sensor_details.csv** - Λεπτομερή στατιστικά για κάθε αισθητήρα
   - Συνολικές μετρήσεις
   - Χρονικό εύρος (πρώτη/τελευταία μέτρηση)
   - Κατηγορία αισθητήρα
   - Στατιστικά τιμών (min, max, mean, std)
   - Sampling frequency (πόσο συχνά μετρά)

3. **daily_coverage.csv** - Μετρήσεις ανά ημέρα
   - Πόσες μετρήσεις έχει κάθε ημέρα
   - Για να δεις αν υπάρχουν gaps

### 📊 Visualizations (PNG)
1. **timeline.png** - Χρονοσειρά μετρήσεων (ωριαία)
2. **top_sensors.png** - Top 20 αισθητήρες με τις περισσότερες μετρήσεις
3. **sensor_categories.png** - Pie chart με κατηγορίες αισθητήρων
4. **activity_heatmap.png** - Heatmap δραστηριότητας (ημέρα × ώρα)

### 📝 Reports
1. **exploration_report.html** - Πλήρης HTML αναφορά (άνοιξε με browser)
2. **quality_report.json** - Data quality metrics (JSON)
3. **metadata.json** - Πλήρη metadata του dataset

## 🔍 Τι ελέγχει το script

### 1. **Βασικές Πληροφορίες**
- Μέγεθος αρχείου
- Συνολικές γραμμές
- Πεδία και τύποι δεδομένων
- Memory usage

### 2. **Χρονικό Εύρος**
- Ημερομηνία έναρξης/λήξης
- Διάρκεια (ημέρες, ώρες)
- Ημερήσια κάλυψη
- Insertion lag (καθυστέρηση εισαγωγής στη βάση)

### 3. **Ανάλυση Αισθητήρων**
- Πόσοι μοναδικοί αισθητήρες
- Κατηγοριοποίηση (Power, Energy, Temperature, κτλ.)
- Στατιστικά ανά αισθητήρα
- Top sensors
- Sampling frequency

### 4. **Ποιότητα Δεδομένων**
- ✅ Missing values
- ✅ Duplicate rows
- ✅ Duplicate IDs
- ✅ Value/State consistency
- ✅ Timestamp issues (future timestamps, unparseable)
- ✅ Data source distribution

### 5. **Temporal Patterns**
- Ωριαία κατανομή μετρήσεων
- Ημερήσια δραστηριότητα
- Heatmap patterns

## 📖 Άνοιγμα Αποτελεσμάτων

### Για HTML Report:
```bash
open exploration_results/exploration_report.html
```

### Για CSV αρχεία:
```bash
# Με Excel/Numbers
open exploration_results/sensor_details.csv

# Ή με terminal
column -t -s, exploration_results/sensor_details.csv | less -S
```

### Για εικόνες:
```bash
open exploration_results/*.png
```

## ⚡ Συμβουλές

1. **Πρώτη φορά;** Ξεκίνα με sampling (2M rows) για γρήγορα αποτελέσματα
2. **Μεγάλο dataset?** Το sampling είναι αρκετό για exploratory analysis
3. **Production analysis?** Τρέξε χωρίς sampling αλλά κάνε υπομονή
4. **Προβλήματα με memory?** Μείωσε το sample size σε 1M ή 500K

## 🐛 Troubleshooting

### ImportError: No module named 'X'
```bash
# Βεβαιώσου ότι είναι ενεργοποιημένο το venv
source .venv/bin/activate
pip install -r requirements.txt
```

### MemoryError
```bash
# Χρησιμοποίησε μικρότερο sample
python explore_iot_dataset.py --input ... --output-dir ... --sample 500000
```

### FileNotFoundError
```bash
# Έλεγξε ότι είσαι στο σωστό directory
pwd  # Should show: /Volumes/KINGSTON/Project_new_dataset_ml_iot_oct
ls new_iot_dataset/  # Should show: measurements-23-10-25.csv
```

## 📞 Επόμενα Βήματα

Μετά την exploratory analysis, μπορείς να:
1. Φιλτράρεις συγκεκριμένους αισθητήρες για ML
2. Δημιουργήσεις time series datasets
3. Τρέξεις το ThesisML pipeline για forecasting
4. Εξάγεις power/energy sensors για ενεργειακή ανάλυση
