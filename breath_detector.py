import os
import json
import pandas as pd
import numpy as np
import time
import torch
import torch.nn as nn
from datetime import datetime, timedelta
from scipy import signal
import psycopg2
from psycopg2.extras import RealDictCursor, Json
from pathlib import Path
import pickle
import logging
from typing import Optional, List, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== CONFIGURATION LOADING =================

def load_config(config_file="simple_config.txt"):
    """Load configuration from file"""
    config = {}
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, config_file)
    
    if not os.path.exists(config_path):
        if os.path.exists(config_file):
            config_path = config_file
        else:
            logger.error(f"Configuration file not found: {config_path}")
            return None
    
    try:
        current_section = None
        with open(config_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                if line.endswith(':'):
                    current_section = line[:-1].strip()
                    config[current_section] = {}
                elif ':' in line:
                    try:
                        key, value = line.split(':', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        # Convert types
                        if value.lower() == 'true':
                            value = True
                        elif value.lower() == 'false':
                            value = False
                        elif value.isdigit():
                            value = int(value)
                        elif '.' in value and value.replace('.', '').isdigit():
                            value = float(value)
                        elif (value.startswith('"') and value.endswith('"')) or \
                             (value.startswith("'") and value.endswith("'")):
                            value = value[1:-1]
                        
                        if current_section:
                            config[current_section][key] = value
                        else:
                            config[key] = value
                    except ValueError:
                        continue
        
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        return None

# Load global configuration
CONFIG = load_config()
if not CONFIG:
    logger.error("Failed to load configuration. Exiting...")
    exit(1)

# Extract configurations
DB_CONFIG = CONFIG['input_database']
OUTPUT_DB_CONFIG = CONFIG.get('output_database', {})
PROCESSING_CONFIG = CONFIG['processing']
FOLDERS_CONFIG = CONFIG['folders']
SAVE_FILES_CONFIG = CONFIG['save_files']
FILTERS_CONFIG = CONFIG['filters']

# Configure folders
basedir = FOLDERS_CONFIG.get('base_path', os.getcwd())
OUTPUT_PROCESSED_FOLDER = os.path.join(basedir, "ProcessedBreaths_RT")
OUTPUT_CLASSIFIED_FOLDER = os.path.join(basedir, "ClassifiedBreaths_RT")
STATE_FILE = os.path.join(basedir, "realtime_state.pkl")

# Model path handling
model_file = CONFIG.get('model_file') or \
             CONFIG.get('filters', {}).get('model_file', 'best_model.pth')
MODEL_PATH = os.path.join(basedir, model_file)

# Create output folders if needed
if SAVE_FILES_CONFIG.get('processed', False) or SAVE_FILES_CONFIG.get('classified', False):
    for folder in [OUTPUT_PROCESSED_FOLDER, OUTPUT_CLASSIFIED_FOLDER]:
        os.makedirs(folder, exist_ok=True)

# Processing configuration
TARGET_SAMPLES = PROCESSING_CONFIG['samples']
POLLING_INTERVAL = PROCESSING_CONFIG['check_every_seconds']
MIN_BATCH_SIZE = PROCESSING_CONFIG['min_cycles_to_process']
MAX_BATCH_SIZE = PROCESSING_CONFIG['max_cycles_per_batch']
TARGET_TRIGGER = FILTERS_CONFIG['trigger']
TARGET_MODE = FILTERS_CONFIG['mode']
SAMPLE_RATE = 200  # Hz

# ==================== STATE MANAGEMENT =================

class RealtimeState:
    def __init__(self):
        self.last_processed_id: int = 0
        self.last_processed_timestamp: Optional[datetime] = None
        self.total_processed_records: int = 0
        self.total_valid_cycles: int = 0
        self.batch_counter: int = 0
        self.start_time: datetime = datetime.now()
    
    def save(self):
        """Save state to disk"""
        try:
            with open(STATE_FILE, 'wb') as f:
                pickle.dump(self, f)
        except Exception as e:
            logger.error(f"Error saving state: {e}")
    
    @classmethod
    def load(cls) -> 'RealtimeState':
        """Load state from disk"""
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'rb') as f:
                    state = pickle.load(f)
                logger.info(f"State loaded: last ID={state.last_processed_id}")
                return state
            except Exception as e:
                logger.error(f"Error loading state: {e}")
        
        logger.info("Starting with new state")
        return cls()

# ==================== LSTM MODEL CLASS =================

class LSTMClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, num_classes):
        super(LSTMClassifier, self).__init__()
        self.arch = 'lstm'
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers
        )
        
        self.hidden2label = nn.Sequential(
            nn.Linear(hidden_dim, num_classes),
        )
    
    def forward(self, x):
        x = x.permute(2, 0, 1)
        lstm_out, (h, c) = self.lstm(x)
        y = self.hidden2label(lstm_out[-1])
        return y

# ==================== DATABASE FUNCTIONS =================

def get_db_connection():
    """Create PostgreSQL connection"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        logger.error(f"Database connection error: {e}")
        return None

def create_output_table():
    """Create output table if enabled"""
    if not OUTPUT_DB_CONFIG.get('enabled', False):
        return True
    
    if (DB_CONFIG['host'] == OUTPUT_DB_CONFIG['host'] and 
        DB_CONFIG['database'] == OUTPUT_DB_CONFIG['database']):
        conn = get_db_connection()
    else:
        try:
            conn = psycopg2.connect(
                host=OUTPUT_DB_CONFIG['host'],
                database=OUTPUT_DB_CONFIG['database'],
                user=OUTPUT_DB_CONFIG['user'],
                password=OUTPUT_DB_CONFIG['password'],
                port=OUTPUT_DB_CONFIG['port']
            )
        except Exception as e:
            logger.error(f"Output database connection error: {e}")
            return False
    
    if not conn:
        return False
    
    try:
        cur = conn.cursor()
        table_name = OUTPUT_DB_CONFIG.get('table_name', 'classified_cycles')
        
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id SERIAL PRIMARY KEY,
            nhc VARCHAR(50) NOT NULL,
            time TIMESTAMP WITH TIME ZONE NOT NULL,
            ti_new REAL,
            ti REAL,
            te REAL,
            cycle_duration REAL,
            trigger VARCHAR(10),
            bcmode VARCHAR(20),
            air_hunger_class INTEGER,
            classification_confidence REAL,
            class_probabilities JSONB,
            pressure_resampled REAL[],
            source_record_id INTEGER,
            processed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        
        CREATE INDEX IF NOT EXISTS idx_{table_name}_nhc_time ON {table_name}(nhc, time);
        CREATE INDEX IF NOT EXISTS idx_{table_name}_processed_at ON {table_name}(processed_at);
        """
        
        cur.execute(create_table_sql)
        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"Table '{table_name}' created/verified")
        return True
    except Exception as e:
        logger.error(f"Error creating output table: {e}")
        if conn:
            conn.close()
        return False

def fetch_new_records(state: RealtimeState) -> List[Dict]:
    """Fetch only NEW records since last query"""
    conn = get_db_connection()
    if not conn:
        return []
    
    try:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        query = """
        SELECT id, pid, tsinit, tsend, waveforms, vitalsigns, eventmarks, 
               jsonwfpath, jsonnumpath, jsoneventpath, created_at
        FROM public.datarecord 
        WHERE id > %s
        ORDER BY id ASC
        LIMIT 100
        """
        
        cur.execute(query, (state.last_processed_id,))
        records = cur.fetchall()
        
        cur.close()
        conn.close()
        
        if records:
            logger.info(f"Found {len(records)} new records")
        
        return records
    except Exception as e:
        logger.error(f"Error fetching new records: {e}")
        if conn:
            conn.close()
        return []

# ==================== SIGNAL PROCESSING FUNCTIONS =================

def resample_signal(signal_data, target_length):
    """Resample signal to target length"""
    if len(signal_data) == target_length:
        return signal_data
    
    if len(signal_data) == 0:
        return [0.0] * target_length
    
    original_indices = np.linspace(0, len(signal_data) - 1, len(signal_data))
    target_indices = np.linspace(0, len(signal_data) - 1, target_length)
    resampled = np.interp(target_indices, original_indices, signal_data)
    
    return resampled.tolist()

def extract_ti_segment(paw_signal, event, record_start_time, event_index):
    """Extract Ti segment and calculate parameters"""
    try:
        ti = event.get('Ti', 0)
        te = event.get('Te', 0)
        
        if ti <= 0:
            return [], None, None, None, None
        
        cycle_duration = ti + te if te > 0 else ti * 2
        ti_new = ti
        
        event_time_str = event.get('time', '')
        samples_offset = 0
        
        if event_time_str and record_start_time:
            try:
                event_time = datetime.fromisoformat(event_time_str.replace('Z', '+00:00'))
                if isinstance(record_start_time, str):
                    record_start_time = datetime.fromisoformat(record_start_time.replace('Z', '+00:00'))
                
                time_offset = (event_time - record_start_time).total_seconds()
                samples_offset = max(0, int(time_offset * SAMPLE_RATE))
            except:
                samples_offset = event_index * int(cycle_duration * SAMPLE_RATE)
        else:
            samples_offset = event_index * int(cycle_duration * SAMPLE_RATE)
        
        ti_samples = int(ti * SAMPLE_RATE)
        samples_length = ti_samples
        
        start_idx = samples_offset
        end_idx = min(samples_offset + ti_samples, len(paw_signal))
        
        if start_idx >= len(paw_signal):
            return [], None, None, None, None
        
        ti_segment = paw_signal[start_idx:end_idx]
        
        if len(ti_segment) > 0:
            return (ti_segment, ti_new, cycle_duration, samples_offset, samples_length)
        else:
            return [], None, None, None, None
    except Exception as e:
        logger.error(f"Error extracting Ti segment: {e}")
        return [], None, None, None, None

# ==================== PROCESSING FUNCTIONS =================

def process_database_record(record):
    """Process database record to extract valid respiratory cycles"""
    try:
        valid_cycles = []
        record_id = record.get('id', 'unknown')
        
        if not record['eventmarks']:
            return []
        
        try:
            eventmarks = json.loads(record['eventmarks']) if isinstance(record['eventmarks'], str) else record['eventmarks']
        except Exception as e:
            logger.error(f"Record {record_id}: Error parsing eventmarks - {e}")
            return []
        
        if not record['waveforms']:
            return []
        
        try:
            waveforms = json.loads(record['waveforms']) if isinstance(record['waveforms'], str) else record['waveforms']
        except Exception as e:
            logger.error(f"Record {record_id}: Error parsing waveforms - {e}")
            return []
        
        # Extract PAW signal
        paw_signal = None
        if isinstance(waveforms, dict):
            if 'PAW' in waveforms:
                if isinstance(waveforms['PAW'], dict) and 'WS' in waveforms['PAW']:
                    paw_signal = waveforms['PAW']['WS']
                elif isinstance(waveforms['PAW'], list):
                    paw_signal = waveforms['PAW']
            else:
                for key in waveforms.keys():
                    if key.upper() in ['PAW', 'PRESSURE', 'PRES', 'P']:
                        if isinstance(waveforms[key], dict) and 'WS' in waveforms[key]:
                            paw_signal = waveforms[key]['WS']
                            break
                        elif isinstance(waveforms[key], list):
                            paw_signal = waveforms[key]
                            break
        
        if paw_signal is None or len(paw_signal) == 0:
            return []
        
        record_start_time = record.get('tsinit')
        
        for i, event in enumerate(eventmarks):
            try:
                trigger = event.get('trigger', '')
                mode = event.get('mode', '')
                ti = event.get('Ti', 0)
                te = event.get('Te', 0)
                
                # Apply filters
                if trigger != TARGET_TRIGGER or mode != TARGET_MODE or ti <= 0:
                    continue
                
                ti_segment, ti_new, cycle_duration, samples_offset, samples_length = extract_ti_segment(
                    paw_signal, event, record_start_time, i)
                
                if len(ti_segment) == 0 or ti_new is None:
                    continue
                
                # Resample to target length
                paw_resampled = resample_signal(ti_segment, TARGET_SAMPLES)
                
                # Process event time
                event_time_str = event.get('time', '')
                try:
                    event_time = datetime.fromisoformat(event_time_str.replace('Z', '+00:00'))
                except:
                    event_time = datetime.now()
                
                # Create processed cycle
                processed_cycle = {
                    'NHC': record['pid'],
                    'Time': event_time,
                    'ti_new': ti_new,
                    'ti': ti,
                    'te': te,
                    'cycle_duration': cycle_duration,
                    'samples_offset': samples_offset,
                    'samples_length': samples_length,
                    'BCMode_20': mode,
                    'Trigger': trigger,
                    'Pressure_Resampled': paw_resampled,
                    'Source_Record_ID': record['id'],
                    'Ti_Segment_Original_Length': len(ti_segment)
                }
                
                valid_cycles.append(processed_cycle)
            except Exception as e:
                logger.error(f"Error processing event {i} in record {record_id}: {e}")
                continue
        
        if valid_cycles:
            logger.info(f"Record {record_id}: {len(valid_cycles)} valid cycles extracted")
        
        return valid_cycles
    except Exception as e:
        logger.error(f"Error processing record: {e}")
        return []

# ==================== CLASSIFICATION FUNCTIONS =================

def load_classifier_model():
    """Load LSTM model for classification"""
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model not found at {MODEL_PATH}")
        return None
    
    try:
        device = torch.device("cpu")
        model = LSTMClassifier(1, 128, 2, 3)
        model.to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        logger.info("Model loaded successfully")
        return model, device
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

def classify_cycles_batch(cycles_batch, model, device):
    """Classify a batch of respiratory cycles"""
    if not cycles_batch or not model:
        return cycles_batch
    
    try:
        pressure_data = []
        for cycle in cycles_batch:
            pressure_values = cycle['Pressure_Resampled']
            if len(pressure_values) < TARGET_SAMPLES:
                pressure_values.extend([pressure_values[-1]] * (TARGET_SAMPLES - len(pressure_values)))
            elif len(pressure_values) > TARGET_SAMPLES:
                pressure_values = pressure_values[:TARGET_SAMPLES]
            pressure_data.append(pressure_values)
        
        pressure_array = np.array(pressure_data, dtype=np.float32)
        X_torch = torch.unsqueeze(torch.FloatTensor(pressure_array), 1)
        
        with torch.no_grad():
            logits = model(X_torch)
            probabilities = torch.softmax(logits, dim=1)
            max_probs, predictions = torch.max(probabilities, 1)
            
            predictions = predictions.cpu().numpy()
            max_probs = max_probs.cpu().numpy()
            probabilities = probabilities.cpu().numpy()
        
        for i, cycle in enumerate(cycles_batch):
            cycle['AIR_HUNGER'] = int(predictions[i])
            cycle['Classification_Confidence'] = float(max_probs[i])
            cycle['Class_Probabilities'] = probabilities[i].tolist()
        
        return cycles_batch
    except Exception as e:
        logger.error(f"Error classifying cycles: {e}")
        return cycles_batch

# ==================== OUTPUT FUNCTIONS =================

def save_to_parquet_files(cycles_batch, batch_number):
    """Save parquet files if enabled"""
    if not cycles_batch:
        return None, None
    
    processed_file = None
    classified_file = None
    
    df_data = []
    for cycle in cycles_batch:
        row = {
            'NHC': cycle['NHC'],
            'time': cycle['Time'].isoformat(),
            'ti_new_samples': int(cycle['ti_new'] * SAMPLE_RATE),
            'ti_samples': int(cycle['ti'] * SAMPLE_RATE),
            'te_samples': int(cycle['te'] * SAMPLE_RATE),
            'samples_offset': cycle['samples_offset'],
            'samples_length': cycle['samples_length'],
            'Trigger': cycle['Trigger'],
            'BCMode_20': cycle['BCMode_20']
        }
        
        pressure_values = cycle['Pressure_Resampled']
        for i in range(TARGET_SAMPLES):
            row[f'{i}'] = pressure_values[i] if i < len(pressure_values) else 0.0
        
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    if SAVE_FILES_CONFIG.get('processed', False):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        processed_file = os.path.join(OUTPUT_PROCESSED_FOLDER, 
                                     f"RT_batch_{batch_number:04d}_{timestamp}__80samples__.parquet")
        df.to_parquet(processed_file, index=False)
    
    if SAVE_FILES_CONFIG.get('classified', False):
        df_classified = df.copy()
        df_classified['AIR_HUNGER'] = [cycle['AIR_HUNGER'] for cycle in cycles_batch]
        df_classified['Classification_Confidence'] = [cycle.get('Classification_Confidence', 0.0) 
                                                      for cycle in cycles_batch]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        classified_file = os.path.join(OUTPUT_CLASSIFIED_FOLDER, 
                                      f"RT_batch_{batch_number:04d}_{timestamp}__Classified__.parquet")
        df_classified.to_parquet(classified_file, index=False)
    
    return processed_file, classified_file

def save_to_database(classified_cycles):
    """Save results to database if enabled"""
    if not OUTPUT_DB_CONFIG.get('enabled', False) or not classified_cycles:
        return 0
    
    if (DB_CONFIG['host'] == OUTPUT_DB_CONFIG['host'] and 
        DB_CONFIG['database'] == OUTPUT_DB_CONFIG['database']):
        conn = get_db_connection()
    else:
        try:
            conn = psycopg2.connect(
                host=OUTPUT_DB_CONFIG['host'],
                database=OUTPUT_DB_CONFIG['database'],
                user=OUTPUT_DB_CONFIG['user'],
                password=OUTPUT_DB_CONFIG['password'],
                port=OUTPUT_DB_CONFIG['port']
            )
        except Exception as e:
            logger.error(f"Output database connection error: {e}")
            return 0
    
    if not conn:
        return 0
    
    try:
        cur = conn.cursor()
        table_name = OUTPUT_DB_CONFIG.get('table_name', 'classified_cycles')
        saved_count = 0
        
        insert_sql = f"""
        INSERT INTO {table_name}
        (nhc, time, ti_new, ti, te, cycle_duration,
         trigger, bcmode, air_hunger_class, classification_confidence, 
         class_probabilities, pressure_resampled, source_record_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        
        for cycle in classified_cycles:
            try:
                cur.execute(insert_sql, (
                    cycle['NHC'],
                    cycle['Time'],
                    cycle['ti_new'],
                    cycle['ti'],
                    cycle['te'],
                    cycle['cycle_duration'],
                    cycle['Trigger'],
                    cycle['BCMode_20'],
                    cycle['AIR_HUNGER'],
                    cycle['Classification_Confidence'],
                    Json(cycle['Class_Probabilities']),
                    cycle['Pressure_Resampled'],
                    cycle['Source_Record_ID']
                ))
                conn.commit()  # Commit after each successful insert
                saved_count += 1
            except Exception as e:
                logger.error(f"Error saving cycle: {e}")
                conn.rollback()  # Rollback this specific failed insert
                continue
        
        cur.close()
        conn.close()
        
        if saved_count > 0:
            logger.info(f"{saved_count} cycles saved to database")
        
        return saved_count
    except Exception as e:
        logger.error(f"Error saving to database: {e}")
        if conn:
            conn.rollback()
            conn.close()
        return 0

# ==================== REAL-TIME PROCESSOR =================

def realtime_processor():
    """Main real-time processor function"""
    logger.info("="*80)
    logger.info("RESPIRATORY CYCLE CLASSIFICATION SYSTEM")
    logger.info("="*80)
    logger.info(f"Source database: {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}")
    logger.info(f"Save to database: {'YES' if OUTPUT_DB_CONFIG.get('enabled', False) else 'NO'}")
    logger.info(f"Save parquets: Processed={'YES' if SAVE_FILES_CONFIG.get('processed', False) else 'NO'}, "
                f"Classified={'YES' if SAVE_FILES_CONFIG.get('classified', False) else 'NO'}")
    logger.info(f"Filters: trigger='{TARGET_TRIGGER}', mode='{TARGET_MODE}'")
    logger.info("="*80)
    
    if OUTPUT_DB_CONFIG.get('enabled', False):
        if not create_output_table():
            logger.error("Failed to create output table. Exiting...")
            return
    
    state = RealtimeState.load()
    
    model_result = load_classifier_model()
    if not model_result:
        logger.error("Failed to load model. Exiting...")
        return
    
    model, device = model_result
    cycles_buffer = []
    last_output_time = datetime.now()
    
    logger.info(f"Monitoring started from ID > {state.last_processed_id}")
    
    try:
        while True:
            loop_start = time.time()
            new_records = fetch_new_records(state)
            
            if new_records:
                logger.info(f"Processing {len(new_records)} new records...")
                
                for record in new_records:
                    cycles = process_database_record(record)
                    
                    if cycles:
                        cycles_buffer.extend(cycles)
                        state.total_valid_cycles += len(cycles)
                    
                    state.last_processed_id = record['id']
                    state.total_processed_records += 1
                
                if len(cycles_buffer) >= MIN_BATCH_SIZE:
                    logger.info(f"Classifying {len(cycles_buffer)} cycles...")
                    
                    batch_to_process = cycles_buffer[:MAX_BATCH_SIZE]
                    cycles_buffer = cycles_buffer[MAX_BATCH_SIZE:]
                    
                    classified_cycles = classify_cycles_batch(batch_to_process, model, device)
                    state.batch_counter += 1
                    
                    save_to_parquet_files(classified_cycles, state.batch_counter)
                    save_to_database(classified_cycles)
                    
                    classifications = [c['AIR_HUNGER'] for c in classified_cycles]
                    class_counts = np.bincount(classifications, minlength=3)
                    logger.info(f"Classifications: Class0={class_counts[0]}, "
                              f"Class1={class_counts[1]}, Class2={class_counts[2]}")
                    
                    last_output_time = datetime.now()
                
                state.save()
            else:
                current_time = datetime.now()
                elapsed_since_last = (current_time - last_output_time).total_seconds()
                
                if cycles_buffer and elapsed_since_last > 30:
                    logger.info(f"Processing remaining buffer ({len(cycles_buffer)} cycles)...")
                    
                    classified_cycles = classify_cycles_batch(cycles_buffer, model, device)
                    state.batch_counter += 1
                    
                    save_to_parquet_files(classified_cycles, state.batch_counter)
                    save_to_database(classified_cycles)
                    
                    cycles_buffer = []
                    last_output_time = current_time
                    state.save()
            
            if state.total_processed_records % 20 == 0 and state.total_processed_records > 0:
                uptime = datetime.now() - state.start_time
                logger.info(f"Statistics: Uptime={uptime}, Records={state.total_processed_records}, "
                          f"Valid Cycles={state.total_valid_cycles}, Batches={state.batch_counter}, "
                          f"Buffer={len(cycles_buffer)}")
            
            loop_time = time.time() - loop_start
            sleep_time = max(0, POLLING_INTERVAL - loop_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        logger.info("\nStopping system...")
        
        if cycles_buffer:
            logger.info(f"Saving {len(cycles_buffer)} remaining cycles...")
            classified_cycles = classify_cycles_batch(cycles_buffer, model, device)
            state.batch_counter += 1
            
            save_to_parquet_files(classified_cycles, state.batch_counter)
            save_to_database(classified_cycles)
        
        state.save()
        
        uptime = datetime.now() - state.start_time
        logger.info(f"FINAL SUMMARY:")
        logger.info(f"Active time: {uptime}")
        logger.info(f"Processed records: {state.total_processed_records}")
        logger.info(f"Classified cycles: {state.total_valid_cycles}")
        logger.info(f"Generated batches: {state.batch_counter}")
        logger.info("System stopped correctly")

if __name__ == "__main__":
    try:
        import psycopg2
        import torch
    except ImportError as e:
        logger.error(f"Missing dependencies: {e}")
        logger.error("Install with: pip install psycopg2-binary torch")
        exit(1)
    
    logger.info("\nLOADED CONFIGURATION:")
    logger.info(f"Source database: {DB_CONFIG['database']} @ {DB_CONFIG['host']}")
    if OUTPUT_DB_CONFIG.get('enabled', False):
        logger.info(f"Target database: {OUTPUT_DB_CONFIG['database']} @ {OUTPUT_DB_CONFIG['host']}")
        logger.info(f"Target table: {OUTPUT_DB_CONFIG.get('table_name', 'classified_cycles')}")
    else:
        logger.info("Target database: DISABLED")
    
    logger.info(f"Processed parquet files: {'ENABLED' if SAVE_FILES_CONFIG.get('processed', False) else 'DISABLED'}")
    logger.info(f"Classified parquet files: {'ENABLED' if SAVE_FILES_CONFIG.get('classified', False) else 'DISABLED'}")
    
    model_name = CONFIG.get('model_file') or \
                 CONFIG.get('filters', {}).get('model_file', 'best_model.pth')
    
    logger.info(f"Model: {model_name}")
    logger.info(f"Filters: trigger={TARGET_TRIGGER}, mode={TARGET_MODE}")
    logger.info(f"Processing: {MIN_BATCH_SIZE}-{MAX_BATCH_SIZE} cycles, every {POLLING_INTERVAL}s")
    
    realtime_processor()