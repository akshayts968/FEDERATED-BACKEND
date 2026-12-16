import torch
from dotenv import load_dotenv
load_dotenv()
import ssl
import gzip
import base64
import datetime
import threading
import queue
import requests
import random
import gc
import io
import jwt
from functools import wraps
from flask import Flask, request, jsonify
from flask_cors import CORS
from model import BrainTumorCNN, MODEL_REGISTRY, create_model, ModalityGatekeeper
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import numpy as np
import hashlib
import json
import time
import mysql.connector
from mysql.connector import pooling
try:
    from pymongo import MongoClient
    import gridfs
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import os
import json
import smtplib
from email.mime.text import MIMEText
import random
from werkzeug.security import generate_password_hash, check_password_hash
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import subprocess
import os
from flask import request
import zipfile
from email.utils import formataddr
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email import encoders
import urllib3
import logging
import os # Just ensuring this is imported if it isn't already at the top
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, classification_report
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET', 'fallback-secret-key')

# 🤫 SILENCE THE FLASK/WERKZEUG SPAM 🤫
# This stops Flask from printing every single HTTP request, only printing actual crashes.
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', 3306)),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD'),  
    'database': os.getenv('DB_NAME', 'fl_audit_db')
}

print("\n--- DEBUG: DATABASE CONFIG ---")
print(f"Host: {DB_CONFIG['host']}")
print(f"User: {DB_CONFIG['user']}")
print(f"Database: {DB_CONFIG['database']}")
print("------------------------------\n")
'''HOSPITAL_CREDENTIALS = {
    "admin": {"password": "admin_password", "role": "ADMIN"},
    "hospital_a": {"password": "password123", "role": "HOSPITAL"},
    "hospital_b": {"password": "password456", "role": "HOSPITAL"}
}
'''

client_config_str = os.getenv("CLIENT_CONFIG", "{}")
CLIENT_CONFIG = json.loads(client_config_str)



REQUIRED_CLIENTS = ["hospital_a", "hospital_b"]
CLIENTS_PER_ROUND = int(os.getenv("CLIENTS_PER_ROUND", 1))
CHUNK_SIZE = 500_000  
SERVER_TEST_PATH = "./data/Test"  
SERVER_VALIDATION_PATH = "./data/Test"  #Testing
 
# --- GLOBAL STATE ---
training_state = {
    "status": "Idle",
    "current_round": 0,
    "total_rounds": 10,
    "accuracy_history": [],
    "loss_history": [],
    "distance_history": [],
    "precision_history": [],  # <-- NEW
    "recall_history": [],     # <-- NEW
    "f1_history": []
}
connected_clients = {}
detailed_logs = []  
global_model = BrainTumorCNN(pretrained=False)
global_models = {}
model_locks = {mid: threading.Lock() for mid in MODEL_REGISTRY}
model_rounds = {mid: 0 for mid in MODEL_REGISTRY}
client_project_assignments = {}


def get_model_for_id(model_id="brain_tumor_mri"):
    if model_id not in global_models:
        global_models[model_id] = create_model(model_id)
        model_locks[model_id] = threading.Lock()
        model_rounds[model_id] = 0
    return global_models[model_id]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = device

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET', 'fallback-secret-key')
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)

# MySQL Connection Pool (skipped when using MongoDB Atlas)
db_pool = None
if not os.getenv("MONGO_URI"):
    try:
        db_pool = pooling.MySQLConnectionPool(
            pool_name="fl_pool",
            pool_size=int(os.getenv("DB_POOL_SIZE", 15)),
            pool_reset_session=True,
            **DB_CONFIG
        )
        print("✅ MySQL Connection Pool successfully initialized.")
    except Exception as pool_err:
        print(f"⚠️ Could not initialize connection pool ({pool_err}). Falling back to direct connections.")

def get_db_connection():
    if db_pool:
        try:
            return db_pool.get_connection()
        except Exception as e:
            print(f"⚠️ Pool connection failed, falling back to direct: {e}")
    return mysql.connector.connect(**DB_CONFIG)


# MongoDB GridFS for persistent .pth model checkpoints
grid_fs = None
MONGO_URI = os.getenv("MONGO_URI")
if MONGO_AVAILABLE and MONGO_URI:
    try:
        _mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        _mongo_db = _mongo_client["federated_models"]
        grid_fs = gridfs.GridFS(_mongo_db)
        print("✅ MongoDB GridFS connected for persistent model storage.")
    except Exception as m_err:
        print(f"⚠️ MongoDB GridFS connection failed: {m_err}")


def save_checkpoint_to_gridfs(filename, state_dict):
    """Saves FP16 checkpoint to disk and MongoDB GridFS."""
    os.makedirs("model", exist_ok=True)
    local_path = os.path.join("model", filename)
    torch.save(state_dict, local_path)
    if grid_fs is not None:
        try:
            fp16 = {k: v.half() if v.is_floating_point() else v for k, v in state_dict.items()}
            buf = io.BytesIO()
            torch.save(fp16, buf, _use_new_zipfile_serialization=False)
            buf.seek(0)
            grid_fs.put(buf.read(), filename=filename)
            print(f"☁️ Saved {filename} to MongoDB GridFS.")
        except Exception as g_err:
            print(f"⚠️ GridFS save failed: {g_err}")

def is_node_revoked(username):
    """Checks MySQL hospital registry for REVOKED status."""
    if not username:
        return False
    user_info = get_user_from_db(username)
    return bool(user_info and user_info.get('status') == 'REVOKED')


def compute_merkle_root(hashes):
    """Computes a SHA-256 Merkle Root over a list of update hashes."""
    if not hashes:
        return hashlib.sha256(b"EMPTY").hexdigest()
    layer = list(hashes)
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        layer = [
            hashlib.sha256((layer[i] + layer[i + 1]).encode()).hexdigest()
            for i in range(0, len(layer), 2)
        ]
    return layer[0]


def get_user_from_db(username):
    """Fetches a user record from MongoDB (with MySQL fallback)."""
    if MONGO_AVAILABLE and MONGO_URI:
        try:
            u = _mongo_db["users"].find_one({"username": username})
            if u:
                return u
        except Exception as m_err:
            print(f"⚠️ MongoDB User Lookup Error: {m_err}")
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True) 
        cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
        user = cursor.fetchone()
        conn.close()
        return user
    except Exception as e:
        print(f"❌ Database User Error: {e}")
        return None
class Block:
    def __init__(self, index, timestamp, client_id, update_hash, status, previous_hash):
        self.index = index
        self.timestamp = timestamp
        self.client_id = client_id
        self.update_hash = update_hash
        self.status = status 
        self.previous_hash = previous_hash
        self.hash = self.calculate_hash()

    def calculate_hash(self):
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "client_id": self.client_id,
            "update_hash": self.update_hash,
            "status": self.status,
            "previous_hash": self.previous_hash
        }, sort_keys=True)
        return hashlib.sha256(block_string.encode()).hexdigest()




class AuditChain:
    def __init__(self):
        self.chain = []
        self.load_chain_from_db()

    def load_chain_from_db(self):
        if MONGO_AVAILABLE and MONGO_URI:
            try:
                rows = list(_mongo_db["audit_ledger"].find().sort("block_index", 1))
                if not rows:
                    self.create_genesis_block()
                else:
                    for row in rows:
                        b = Block(row['block_index'], row['timestamp'], row['client_id'], row['update_hash'], row['status'], row['previous_hash'])
                        b.hash = row['current_hash']
                        self.chain.append(b)
                return
            except Exception as m_err:
                print(f"⚠️ MongoDB AuditChain load error: {m_err}")
                self.create_genesis_block()
                return
        try:
            conn = get_db_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM audit_ledger ORDER BY block_index ASC")
            rows = cursor.fetchall()
            
            if not rows:
                self.create_genesis_block()
            else:
                print(f"🔄 Loading {len(rows)} blocks from MySQL...")
                for row in rows:
                    block = Block(
                        row['block_index'], row['timestamp'], row['client_id'],
                        row['update_hash'], row['status'], row['previous_hash']
                    )
                    block.hash = row['current_hash'] 
                    self.chain.append(block)
            conn.close()
        except Exception as e:
            print(f"❌ Database Error: {e}")
            self.create_genesis_block()

    def create_genesis_block(self):
        genesis = Block(0, time.time(), "GENESIS", "0", "INIT", "0")
        self.save_block_to_db(genesis)
        self.chain.append(genesis)

    def get_latest_block(self):
        return self.chain[-1]

    def add_block(self, client_id, weights_dict, status):
        weights_str = str(weights_dict.keys())
        weight_hash = hashlib.sha256(weights_str.encode()).hexdigest()
        prev_block = self.get_latest_block()
        new_block = Block(len(self.chain), time.time(), client_id, weight_hash, status, prev_block.hash)
        
        if self.save_block_to_db(new_block):
            self.chain.append(new_block)
            print(f"🔗 BLOCKCHAIN: Added Block #{new_block.index} to MySQL | Status: {status}")

    def save_block_to_db(self, block):
        if MONGO_AVAILABLE and MONGO_URI:
            try:
                _mongo_db["audit_ledger"].insert_one({
                    "block_index": block.index,
                    "timestamp": block.timestamp,
                    "client_id": block.client_id,
                    "update_hash": block.update_hash,
                    "status": block.status,
                    "previous_hash": block.previous_hash,
                    "current_hash": block.hash,
                })
                return True
            except Exception as m_err:
                print(f"⚠️ MongoDB save_block error: {m_err}")
                return False
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            sql = """INSERT INTO audit_ledger 
                     (block_index, timestamp, client_id, update_hash, status, previous_hash, current_hash) 
                     VALUES (%s, %s, %s, %s, %s, %s, %s)"""
            val = (block.index, block.timestamp, block.client_id, 
                   block.update_hash, block.status, block.previous_hash, block.hash)
            cursor.execute(sql, val)
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"❌ Failed to save block to DB: {e}")
            return False

    def is_chain_valid(self):
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            prev = self.chain[i-1]
            if current.hash != current.calculate_hash(): return False
            if current.previous_hash != prev.hash: return False
        return True
    def refresh_chain(self):
        """Forces a reload from MySQL to Memory."""
        print("🔄 Force Refreshing Blockchain from Database...")
        self.chain = [] 
        self.load_chain_from_db()

audit_ledger = AuditChain()


def generate_hospital_mtls_certs(username):
    os.makedirs("client_certs", exist_ok=True)
    
    client_key = f"client_certs/{username}.key"
    client_csr = f"client_certs/{username}.csr"
    client_crt = f"client_certs/{username}.crt"
    client_conf = f"client_certs/{username}.conf"

    # 1. Create a single config file for BOTH identity and usage
    # Inside server.py -> generate_hospital_mtls_certs
    with open(client_conf, "w") as f:
        f.write(f"""
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no

[req_distinguished_name]
CN = {username}
O = A3K
OU = GEC SKP 22-26 CSE

[v3_req]
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = clientAuth, serverAuth
subjectAltName = @alt_names

[alt_names]
DNS.1 = {username}
DNS.2 = localhost
IP.1 = 127.0.0.1
""")

    try:
        # 2. Generate Private Key
        subprocess.run(["openssl", "genrsa", "-out", client_key, "2048"], check=True, capture_output=True)
        
        # 3. Generate CSR using the config file (-config is the key here!)
        subprocess.run([
            "openssl", "req", "-new", "-key", client_key, 
            "-out", client_csr, 
            "-config", client_conf
        ], check=True, capture_output=True)
        
        # 4. Sign CSR with CA, explicitly pulling the extensions from the config
        subprocess.run([
            "openssl", "x509", "-req", "-in", client_csr, 
            "-CA", "certs/server_ca.crt", 
            "-CAkey", "certs/server_ca.key", 
            "-CAcreateserial", 
            "-out", client_crt, 
            "-days", "365", "-sha256",
            "-extensions", "v3_req",
            "-extfile", client_conf
        ], check=True, capture_output=True)
        
        # Cleanup config file
        os.remove(client_conf)
        
        print(f"🔐 Successfully generated mTLS certificates for {username}")
        return client_key, client_crt
        
    except subprocess.CalledProcessError as e:
        print(f"❌ OpenSSL Error generating certs for {username}: {e.stderr.decode()}")
        return None, None

def verify_mtls_certificate():
    """Extracts the identity (username) from the provided mTLS certificate."""
    # This works because you have context.verify_mode = ssl.CERT_OPTIONAL/REQUIRED
    cert = request.environ.get('peercert')
    
    if not cert:
        return None 

    try:
        # Subject is returned as a tuple of tuples: ((('commonName', 'hospital_a'),),)
        subject = dict(x[0] for x in cert.get('subject', []))
        return subject.get('commonName')
    except Exception as e:
        print(f"⚠️ mTLS extraction error: {e}")
        return None


def get_test_loader(path):
    if not os.path.exists(path): return None
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    dataset = datasets.ImageFolder(root=path, transform=transform)
    return DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

test_loader = get_test_loader(SERVER_TEST_PATH)

def get_validation_loader():
    if not os.path.exists(SERVER_VALIDATION_PATH): return None
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    dataset = datasets.ImageFolder(root=SERVER_VALIDATION_PATH, transform=transform)
    return DataLoader(dataset, batch_size=16, shuffle=False)
def evaluate_model(model, loader):
    if not loader: return 0.0, 0.0, 0.0, 0.0, ""
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    acc = accuracy_score(all_labels, all_preds) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    # --- NEW: Generate the text report ---
    # target_names should match your classes: ['glioma', 'meningioma', 'notumor', 'pituitary']
    target_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    report = classification_report(all_labels, all_preds, target_names=target_names, digits=2)
    
    return acc, precision * 100, recall * 100, f1 * 100, report

def validate_update(client_weights):
    loader = get_validation_loader()
    if not loader: return 100.0
    temp_model = BrainTumorCNN()
    try:
        temp_model.load_state_dict(client_weights)
    except:
        return 100.0
    
    temp_model.eval()
    temp_model.to(device)
    correct, total = 0, 0
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            # Binary Mapping: 2 (No Tumor) -> 0, Others -> 1
            binary_targets = torch.where(labels == 2, 0, 1)
            outputs = temp_model(imgs)
            _, raw_preds = torch.max(outputs.data, 1)
            
            if outputs.shape[1] == 4:
                binary_preds = torch.where(raw_preds == 2, 0, 1)
            else:
                binary_preds = raw_preds
                
            total += binary_targets.size(0)
            correct += (binary_preds == binary_targets).sum().item()
            
    return (correct / total) * 100 if total > 0 else 0

def encode_weights_chunks(model_or_state):
    state = model_or_state.state_dict() if hasattr(model_or_state, 'state_dict') else model_or_state
    buffer = io.BytesIO()
    torch.save(state, buffer, _use_new_zipfile_serialization=False)
    raw = buffer.getvalue()
    buffer.close()
    compressed = gzip.compress(raw, compresslevel=1)
    del raw
    b64 = base64.b64encode(compressed).decode('utf-8')
    del compressed
    gc.collect()
    return [b64[i:i+CHUNK_SIZE] for i in range(0, len(b64), CHUNK_SIZE)]

def decode_weights_chunks(chunks):
    b64 = ''.join(chunks)
    compressed = base64.b64decode(b64)
    del b64
    raw = gzip.decompress(compressed)
    del compressed
    buffer = io.BytesIO(raw)
    del raw
    state_dict = torch.load(buffer, map_location='cpu')
    buffer.close()
    del buffer
    gc.collect()
    return state_dict

def aggregate_securely(global_model, client_data_list, ledger, threshold_std=1.5):
    print("\n>>> 🛡️ RUNNING DYNAMIC SECURITY AGGREGATION...")
    global_flat = torch.cat([p.view(-1) for p in global_model.parameters()])
    
    round_log = {
        "round": training_state['current_round'],
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "clients": []
    }

    client_metrics = []
    print("📊 Analyzing client performance...")
    
    for client_data in client_data_list:
        client_id = client_data['id']
        weights = client_data['weights']
        
        client_flat_list = [weights[k].view(-1) for k in weights]
        client_flat = torch.cat(client_flat_list)
        dist = torch.norm(client_flat - global_flat).item()
        
        val_acc = validate_update(weights)
        
        client_metrics.append({'id': client_id, 'weights': weights, 'dist': dist, 'acc': val_acc})
        print(f"   -> {client_id}: Dist={dist:.1f} | Acc={val_acc:.2f}%")

    scores = [m['acc'] for m in client_metrics]
    best_score = max(scores) if scores else 0.0
    DYNAMIC_THRESHOLD = max(60.0, best_score - 15.0)

    round_log["best_score"] = round(best_score, 2)
    round_log["threshold"] = round(DYNAMIC_THRESHOLD, 2)
    print(f"🌟 Best Score: {best_score:.2f}% | 🛡️ Threshold: {DYNAMIC_THRESHOLD:.2f}%")

    accepted_weights = []
    accepted_distances = [] # 👈 NEW: Track distances safely

    for m in client_metrics:
        client_id = m['id']
        weights = m['weights']
        dist = m['dist']
        acc = m['acc']
        
        status = "ACCEPTED"
        reason = "Valid Update"

        if dist > 500.0:
            status = "REJECTED"
            reason = f"Gradient Explosion (Dist {dist:.1f})"
            print(f"⚠️ Client {client_id} REJECTED! ({reason})")
            ledger.add_block(client_id, weights, "REJECTED_HUGE_GRADIENT")
        elif acc < DYNAMIC_THRESHOLD:
            status = "REJECTED"
            reason = f"Low Accuracy ({acc:.1f}% < {DYNAMIC_THRESHOLD:.1f}%)"
            print(f"⚠️ Client {client_id} REJECTED! ({reason})")
            ledger.add_block(client_id, weights, "REJECTED_BAD_MODEL")
        else:
            print(f"✅ Client {client_id} Accepted.")
            ledger.add_block(client_id, weights, "ACCEPTED")
            accepted_weights.append(weights)
            accepted_distances.append(dist) # 👈 Track accepted distance

        # Add to Round Log
        round_log["clients"].append({
            "client_id": client_id,
            "distance": round(dist, 2),
            "accuracy": round(acc, 2),
            "status": status,
            "reason": reason
        })

    detailed_logs.append(round_log)

    # 👈 NEW: Calculate history perfectly AFTER the loop finishes
    if accepted_distances:
        avg_dist = sum(accepted_distances) / len(accepted_distances)
        training_state["distance_history"].append(avg_dist)
    else:
        training_state["distance_history"].append(0.0)

    if not accepted_weights:
        print("CRITICAL: All clients rejected! Keeping previous model.")
        return global_model.state_dict()

    # Byzantine-Resilient Coordinate-Wise Trimmed Mean + FedBN Aggregation
    avg_weights = {}
    global_state = global_model.state_dict()
    for key in accepted_weights[0].keys():
        # FedBN: keep BatchNorm running stats local
        if any(bn in key for bn in ("running_mean", "running_var", "num_batches_tracked")):
            avg_weights[key] = global_state[key]
            continue
        stacked = torch.stack([w[key].float() for w in accepted_weights], dim=0)
        if stacked.shape[0] >= 5:
            trim_k = max(1, int(0.1 * stacked.shape[0]))
            sorted_vals, _ = torch.sort(stacked, dim=0)
            trimmed = sorted_vals[trim_k:-trim_k]
            avg_weights[key] = trimmed.mean(dim=0).to(global_state[key].dtype)
        else:
            avg_weights[key] = stacked.mean(dim=0).to(global_state[key].dtype)

    return avg_weights

# ==============================================================================
# 🚀 HIGH-CONCURRENCY ASYNCHRONOUS UPDATE PIPELINE (1000+ Hospital Clients)
# ==============================================================================
update_queue = queue.Queue()
aggregation_lock = threading.Lock()
AGGREGATION_BATCH_SIZE = int(os.getenv("AGGREGATION_BATCH_SIZE", 5)) # Flush every 5 updates or timeout
AGGREGATION_TIMEOUT = float(os.getenv("AGGREGATION_TIMEOUT", 15.0)) # Wait max 15 seconds before aggregating

def background_aggregation_worker():
    """Continuously consumes client updates in batches and safely aggregates them."""
    global global_model
    print("⚡ [ASYNC ENGINE] Background Aggregation Worker started for concurrent hospital updates.")
    while True:
        batch = []
        start_wait = time.time()
        
        # Collect updates up to AGGREGATION_BATCH_SIZE or until timeout expires
        while len(batch) < AGGREGATION_BATCH_SIZE:
            time_left = max(0.1, AGGREGATION_TIMEOUT - (time.time() - start_wait))
            try:
                item = update_queue.get(timeout=time_left)
                batch.append(item)
                update_queue.task_done()
            except queue.Empty:
                break
        
        if not batch:
            continue
            
        print(f"\n📦 [ASYNC ENGINE] Processing batch of {len(batch)} client update(s)...")
        with aggregation_lock:
            try:
                curr_params = sum(p.numel() for p in global_model.parameters())
                # Reconstruct client updates for aggregate_securely
                client_updates_for_agg = []
                losses = []
                accuracies = []

                for update_item in batch:
                    user_id = update_item['user']
                    weights = update_item['weights']
                    losses.append(update_item['loss'])
                    accuracies.append(update_item['accuracy'])

                    incoming_params = sum(v.numel() for v in weights.values())
                    if curr_params != incoming_params:
                        global_model = BrainTumorCNN().to(device)
                        curr_params = incoming_params

                    client_updates_for_agg.append({'id': user_id, 'weights': weights})

                # Perform secure multi-client aggregation
                safe_weights = aggregate_securely(global_model, client_updates_for_agg, audit_ledger)
                global_model.load_state_dict(safe_weights)

                # Update training metrics
                training_state["current_round"] = training_state.get("current_round", 0) + 1
                avg_loss = sum(losses) / len(losses)
                avg_acc = sum(accuracies) / len(accuracies)
                training_state["loss_history"].append(avg_loss)
                training_state["accuracy_history"].append(avg_acc)

                # Save checkpoint to disk + MongoDB GridFS
                r = training_state["current_round"]
                save_checkpoint_to_gridfs(f"global_model_v{r}_acc_{avg_acc:.2f}.pth", global_model.state_dict())

                print(f"🎉 [ASYNC ENGINE] Batch aggregation complete! Round: {r} | Avg Acc: {avg_acc:.2f}% | Avg Loss: {avg_loss:.4f}\n")
            except Exception as batch_err:
                print(f"❌ [ASYNC ENGINE] Error during batch aggregation: {batch_err}")
            finally:
                del batch
                gc.collect()

# Start background aggregation worker daemon thread
threading.Thread(target=background_aggregation_worker, daemon=True).start()

def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('x-access-token')
        if not token: return jsonify({'message': 'Token missing'}), 401
        try:
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
        except: return jsonify({'message': 'Invalid token'}), 401
        return f(data, *args, **kwargs)
    return decorated


def require_roles(*allowed_roles):
    """4-tier RBAC decorator (PATIENT, RECEPTIONIST, DOCTOR, HOSPITAL_ADMIN/ADMIN)."""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            token = request.headers.get('x-access-token')
            if not token:
                return jsonify({'message': 'Token missing'}), 401
            try:
                data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
            except Exception:
                return jsonify({'message': 'Invalid token'}), 401
            role = (data.get('role') or '').upper()
            normalized = set(r.upper() for r in allowed_roles)
            if 'HOSPITAL_ADMIN' in normalized:
                normalized.add('ADMIN')
            if role not in normalized:
                return jsonify({'message': 'Forbidden: insufficient role'}), 403
            return f(data, *args, **kwargs)
        return wrapper
    return decorator









def send_otp_email(receiver_email, otp):
    resend_api_key = os.getenv("RESEND_API_KEY")
    if resend_api_key:
        try:
            res = requests.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "from": os.getenv("RESEND_FROM", "onboarding@resend.dev"),
                    "to": [receiver_email],
                    "subject": "FL System Login Verification",
                    "html": f"<p>Your verification code for the Federated Learning System is: <strong>{otp}</strong></p><p>This code will expire in 10 minutes.</p>"
                },
                timeout=10
            )
            if res.status_code in [200, 201]:
                print(f"📧 Resend OTP successfully sent to {receiver_email}")
                return True
            else:
                print(f"⚠️ Resend API error: {res.status_code} - {res.text}")
        except Exception as re_err:
            print(f"⚠️ Resend exception: {re_err}")

    # Fallback to standard SMTP
    sender_email = os.getenv("SMTP_EMAIL")
    sender_password = os.getenv("SMTP_PASSWORD")
    
    if not sender_email or not sender_password:
        print("⚠️ Neither Resend nor SMTP credentials found in .env!")
        return False

    msg = MIMEText(f"Your verification code for the Federated Learning System is: {otp}\n\nThis code will expire in 10 minutes.")
    msg['Subject'] = 'FL System Login Verification'
    msg['From'] = sender_email
    msg['To'] = receiver_email

    try:
        server = smtplib.SMTP(os.getenv("SMTP_SERVER", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", 587)))
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"❌ Failed to send email via SMTP: {e}")
        return False
    





def send_onboarding_email(receiver_email, username, client_crt_path, client_key_path):
    sender_email = os.getenv("SMTP_EMAIL", "admin@federated.org")
    sender_password = os.getenv("SMTP_PASSWORD")
    
    msg = MIMEMultipart('mixed')
    msg['Subject'] = f"🚀 Federated Learning: Node Approved ({username})"
    msg['From'] = formataddr(('FL Central Admin', sender_email))
    msg['To'] = formataddr((username, receiver_email))

    # --- HTML Body ---
    # --- HTML Body ---
    # --- HTML Body ---
    html_content = f"""
    <html>
    <body style="font-family: 'Segoe UI', sans-serif; line-height: 1.6; color: #333; background-color: #f4f7f6; padding: 20px;">
        <div style="max-width: 600px; margin: auto; background: #ffffff; padding: 30px; border-radius: 10px; border-top: 8px solid #3498db; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; text-align: center;">Welcome to the Federation</h2>
            <p>Hello <strong>{username}</strong>,</p>
            <p>Your node has been approved. Please extract the attached ZIP kit to join the global AI training network.</p>
            
            <h4 style="color: #2c3e50; border-bottom: 2px solid #eee;">🛠️ 1. Installation</h4>
            <p>Open your terminal or command prompt inside the extracted folder and install the required Python libraries by running:</p>
            <div style="background: #f1f2f6; border-left: 5px solid #3498db; padding: 10px; font-family: monospace;">
                pip install -r requirements.txt
            </div>

            <h4 style="color: #2c3e50; border-bottom: 2px solid #eee;">⚙️ 2. Configuration</h4>
            <p>Create a file named <strong><code>.env</code></strong> in the extracted folder and add the following lines so your node knows where to connect:</p>
            <div style="background: #2c3e50; color: #fff; padding: 10px; border-radius: 5px; font-family: monospace;">
                HOSPITAL_NAME={username}<br>
                SERVER_URL={os.getenv('PUBLIC_SERVER_URL', 'https://your-server-domain.com:5000')}
            </div>

            <h4 style="color: #2c3e50; border-bottom: 2px solid #eee;">📂 3. File Structure</h4>
            <p>Before running the node, ensure your folder looks exactly like this. The PyTorch script requires the MRI images to be separated into these 4 specific class folders:</p>
            <div style="background: #fdfdfd; border: 1px solid #ddd; padding: 15px; border-radius: 5px; font-family: monospace; white-space: pre; line-height: 1.4; overflow-x: auto;">
📁 extracted_folder/
├── 📄 client.py
├── 📄 model.py
├── 📄 requirements.txt
├── 📄 .env                  <span style="color: #e74c3c;">&lt;-- (You create this)</span>
├── 📁 certs/
│   ├── 🔑 server.crt
│   ├── 🔑 {username}.crt
│   └── 🔑 {username}.key
└── 📁 data/
    └── 📁 Train/
        ├── 📁 glioma_tumor/     <span style="color: #e74c3c;">&lt;-- (Images go inside here)</span>
        ├── 📁 meningioma_tumor/
        ├── 📁 no_tumor/
        └── 📁 pituitary_tumor/
            </div>

            <h4 style="color: #2c3e50; border-bottom: 2px solid #eee;">🚀 3. Start Training (1-Click)</h4>
            <p>You have two simple one-click files (no terminal needed):</p>
            <ul>
                <li><strong><code>train_now.bat</code></strong>: Double-click to train immediately on your local scans and upload model updates to the cloud.</li>
                <li><strong><code>start_node.bat</code></strong>: Double-click to keep your node online as an active background participant.</li>
            </ul>
            
            <p style="margin-top: 20px; font-size: 0.9em; color: #7f8c8d;">
                <em>Note: Your unique security certificates are included in the certs folder. Do not share your <code>.key</code> file with anyone.</em>
            </p>
        </div>
    </body>
    </html>
    """
    msg.attach(MIMEText(html_content, 'html'))

    # --- ZIP & ATTACHMENT LOGIC ---
    zip_filename = f"{username}_onboarding_kit.zip"
    
    # Strictly using your pre-created files
    files_to_zip = [
        'client.py', 
        'model.py', 
        'requirements.txt', 
        'train_now.py',
        'train_now.bat',
        'train_now.sh',
        'start_node.bat',
        'start_node.sh',
        'certs/server.crt', 
        'certs/server_ca.crt', 
        client_crt_path, 
        client_key_path
    ]
    
    try:
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            for file_path in files_to_zip:
                if os.path.exists(file_path):
                    filename = os.path.basename(file_path)
                    # Organize certs into a folder inside the zip, keep scripts in root
                    arcname = f"certs/{filename}" if filename.endswith(('.crt', '.key')) else filename
                    zipf.write(file_path, arcname)
                else:
                    print(f"⚠️ Warning: File {file_path} not found. Skipping...")
        
        with open(zip_filename, "rb") as f:
            part = MIMEBase('application', 'zip')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={zip_filename}')
            msg.attach(part)
            
    except Exception as e:
        print(f"❌ Error creating ZIP: {e}")
        return False

    # --- SENDING ---
    resend_api_key = os.getenv("RESEND_API_KEY")
    if resend_api_key:
        try:
            with open(zip_filename, "rb") as f:
                zip_b64 = base64.b64encode(f.read()).decode('utf-8')

            res = requests.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "from": os.getenv("RESEND_FROM", "onboarding@resend.dev"),
                    "to": [receiver_email],
                    "subject": f"🚀 Federated Learning: Node Approved ({username})",
                    "html": html_content,
                    "attachments": [
                        {
                            "filename": zip_filename,
                            "content": zip_b64
                        }
                    ]
                },
                timeout=20
            )
            if res.status_code in [200, 201]:
                print(f"📧 Resend onboarding email successfully sent to {receiver_email}")
                if os.path.exists(zip_filename):
                    os.remove(zip_filename)
                return True
            else:
                print(f"⚠️ Resend API error: {res.status_code} - {res.text}")
        except Exception as re_err:
            print(f"⚠️ Resend exception: {re_err}")

    # Fallback to standard SMTP
    try:
        if not sender_email or not sender_password:
            print("⚠️ SMTP credentials missing.")
            return False
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        
        # Only remove the temporary ZIP, leave your manual scripts intact
        if os.path.exists(zip_filename): 
            os.remove(zip_filename)
        return True
    except Exception as e:
        print(f"❌ Email failed: {e}")
        return False


    
@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')

    if not username or not password or not email:
        return jsonify({'message': 'Missing fields'}), 400
    pepper = os.getenv("PASSWORD_PEPPER", "fallback_pepper_just_in_case")
    
    # 2. Combine the password and the pepper
    peppered_password = password + pepper
    
    # 3. Hash the combined string
    hashed_password = generate_password_hash(peppered_password)

    otp = str(random.randint(100000, 999999))
    expiry_time = datetime.datetime.now() + datetime.timedelta(minutes=10)

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Check if user already exists
        cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
        existing_user = cursor.fetchone()

        if existing_user:
            # If they exist but never verified, overwrite their old abandoned attempt
            if existing_user['status'] == 'UNVERIFIED':
                sql = """UPDATE users 
                         SET password = %s, email = %s, otp = %s, otp_expiry = %s 
                         WHERE username = %s"""
                cursor.execute(sql, (hashed_password, email, otp, expiry_time, username))
            else:
                # If they are already an active/pending user, block the registration
                conn.close()
                return jsonify({'message': 'Username already exists'}), 400
        else:
            # Brand new user, insert them
            sql = """INSERT INTO users (username, password, email, role, status, otp, otp_expiry) 
                     VALUES (%s, %s, %s, %s, %s, %s, %s)"""
            cursor.execute(sql, (username, hashed_password, email, 'HOSPITAL', 'UNVERIFIED', otp, expiry_time))
            
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database Error: {e}")
        return jsonify({'message': 'Database error during registration.'}), 500

    # Send the email
    email_sent = send_otp_email(email, otp)
    if email_sent:
        return jsonify({'message': 'OTP sent to your email. Please verify to complete registration.', 'requires_otp': True})
    else:
        # Development / Fallback mode: Print OTP to server logs and auto-allow verification on screen
        print(f"🔑 [DEV / FALLBACK OTP] Generated OTP for {username} ({email}): {otp}")
        return jsonify({
            'message': f'Email service offline. Your verification code is: {otp}', 
            'requires_otp': True,
            'otp': otp
        }), 200


@app.route('/verify-register-otp', methods=['POST'])
def verify_register_otp():
    data = request.json
    username = data.get('username')
    user_otp = data.get('otp')

    user_info = get_user_from_db(username)
    if not user_info:
        return jsonify({'message': 'User not found'}), 404

    # Check if OTP matches and is not expired
    if user_info.get('otp') == user_otp:
        if user_info.get('otp_expiry') and user_info.get('otp_expiry') > datetime.datetime.now():
            
            # Clear the OTP and set status to UNAUTHORIZED (waiting for admin approval)
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET otp = NULL, otp_expiry = NULL, status = 'UNAUTHORIZED' WHERE username = %s", (username,))
            conn.commit()
            conn.close()

            return jsonify({'message': 'Email verified successfully! You can now log in.'})
        else:
            return jsonify({'message': 'OTP has expired. Please register again.'}), 401
            
    return jsonify({'message': 'Invalid OTP'}), 401


@app.route('/login', methods=['POST'])
def login():
    auth = request.json or {}
    username = (auth.get('username') or '').strip()
    password = (auth.get('password') or '').strip()

    if not username or not password:
        return jsonify({'message': 'Missing credentials'}), 400

    user_info = get_user_from_db(username)
    pepper = os.getenv("PASSWORD_PEPPER", "fallback_pepper_just_in_case")
    peppered_password = password + pepper

    # Check peppered password first, then fallback to unpeppered
    is_valid = False
    if user_info and user_info.get('password'):
        if check_password_hash(user_info['password'], peppered_password):
            is_valid = True
        elif check_password_hash(user_info['password'], password):
            is_valid = True

    if user_info and is_valid:
        # Block login if they haven't verified their email yet
        if user_info.get('status') == 'UNVERIFIED':
            return jsonify({'message': 'Please verify your email before logging in.'}), 403

        # Issue standard JWT token immediately
        token = jwt.encode({
            'user': username,
            'role': user_info['role'],
            'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
        }, app.config['SECRET_KEY'], algorithm="HS256")
        
        return jsonify({
            'token': token, 
            'role': user_info['role'], 
            'status': user_info.get('status', 'UNAUTHORIZED')
        }), 200
    
    return jsonify({'message': 'Invalid credentials'}), 403








@app.route('/request-access', methods=['POST'])
@token_required
def request_access(token_data):
    username = token_data['user']
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET status = 'PENDING' WHERE username = %s", (username,))
        conn.commit()
        conn.close()
        return jsonify({"message": "Access request sent to Admin.", "status": "PENDING"})
    except Exception as e:
        return jsonify({"message": "Database error"}), 500

@app.route('/admin/pending-users', methods=['GET'])
@token_required
def get_pending_users(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    if MONGO_AVAILABLE and MONGO_URI:
        users = list(_mongo_db["users"].find({"role": "HOSPITAL", "status": "PENDING"}, {"_id": 0, "username": 1, "email": 1, "status": 1}))
        return jsonify(users)
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT username, email, status FROM users WHERE role = 'HOSPITAL' AND status = 'PENDING'")
        users = cursor.fetchall()
        conn.close()
        return jsonify(users)
    except Exception as e:
        return jsonify({"message": "Database error"}), 500



@app.route('/admin/authorize-user', methods=['POST'])
@token_required
def authorize_user(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    
    data = request.json
    target_user = data.get('username')
    new_status = data.get('status') 
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # 1. Update the database status
        cursor.execute("UPDATE users SET status = %s WHERE username = %s", (new_status, target_user))
        
        # 2. If APPROVED, generate certs and send onboarding email
        if new_status == 'APPROVED':
            cursor.execute("SELECT email FROM users WHERE username = %s", (target_user,))
            user_record = cursor.fetchone()
            
            if user_record and user_record.get('email'):
                # 🛡️ GENERATE THE CERTS (This returns the two missing paths)
                key_path, crt_path = generate_hospital_mtls_certs(target_user)
                
                if key_path and crt_path:
                    print(f"📧 Sending onboarding kit to {user_record['email']}...")
                    try:
                        # ✉️ SEND EMAIL (Passing the captured paths here)
                        send_onboarding_email(
                            receiver_email=user_record['email'], 
                            username=target_user, 
                            client_key_path=key_path, 
                            client_crt_path=crt_path
                        )
                    except Exception as mail_err:
                        print(f"⚠️ Could not send email to {user_record['email']}: {mail_err}")
                else:
                    print("❌ Failed to generate certificates. Email not sent.")

        conn.commit()
        conn.close()
        return jsonify({"message": f"User {target_user} is now {new_status}."})

    except Exception as e:
        print(f"Authorize Error: {e}")
        return jsonify({"message": "Database error"}), 500

@app.route('/admin/users', methods=['GET'])
@token_required
def get_all_users(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        # Fetch all HOSPITAL users regardless of their status
        cursor.execute("SELECT username, email, status FROM users WHERE role = 'HOSPITAL'")
        users = cursor.fetchall()
        conn.close()
        return jsonify(users)
    except Exception as e:
        return jsonify({"message": "Database error"}), 500


@app.route('/admin/delete-user/<username>', methods=['DELETE'])
@token_required
def delete_user(token_data, username):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE username = %s AND role = 'HOSPITAL'", (username,))
        conn.commit()
        conn.close()
        
        # Remove from active connections if they are currently online
        if username in connected_clients:
            del connected_clients[username]
            
        return jsonify({"message": f"User {username} has been permanently deleted."})
    except Exception as e:
        return jsonify({"message": "Database error"}), 500





@app.route('/client/download-kit', methods=['GET'])
@token_required
def client_download_kit_endpoint(token_data):
    """Allows the logged-in hospital user to download their own onboarding kit."""
    username = token_data.get('user')
    if not username:
        return jsonify({'message': 'Unauthorized'}), 401

    user_info = get_user_from_db(username)
    if not user_info or user_info.get('status') != 'APPROVED':
        return jsonify({'message': 'Node must be approved by admin to download kit'}), 403

    # Generate certificates if not already generated
    key_path, crt_path = generate_hospital_mtls_certs(username)
    if not key_path or not crt_path:
        return jsonify({'message': 'Failed to generate certificates'}), 500

    zip_filename = f"{username}_onboarding_kit.zip"
    files_to_zip = [
        'client.py', 
        'model.py', 
        'requirements.txt', 
        'train_now.py',
        'train_now.bat',
        'train_now.sh',
        'start_node.bat',
        'start_node.sh',
        'certs/server.crt', 
        'certs/server_ca.crt', 
        crt_path, 
        key_path
    ]

    try:
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            for file_path in files_to_zip:
                if os.path.exists(file_path):
                    filename = os.path.basename(file_path)
                    arcname = f"certs/{filename}" if filename.endswith(('.crt', '.key')) else filename
                    zipf.write(file_path, arcname)

        from flask import send_file
        return send_file(zip_filename, as_attachment=True, download_name=zip_filename)
    except Exception as e:
        return jsonify({'message': f'Error creating zip: {e}'}), 500

@app.route('/admin/download-kit/<username>', methods=['GET'])
@token_required
def download_kit_endpoint(token_data, username):
    """Allows downloading the node onboarding kit directly from the admin dashboard."""
    if token_data['role'] != 'ADMIN':
        return jsonify({'message': 'Access Denied'}), 403

    # Generate certificates if not already generated
    key_path, crt_path = generate_hospital_mtls_certs(username)
    if not key_path or not crt_path:
        return jsonify({'message': 'Failed to generate certificates'}), 500

    zip_filename = f"{username}_onboarding_kit.zip"
    files_to_zip = [
        'client.py', 
        'model.py', 
        'requirements.txt', 
        'train_now.py',
        'train_now.bat',
        'train_now.sh',
        'start_node.bat',
        'start_node.sh',
        'certs/server.crt', 
        'certs/server_ca.crt', 
        crt_path, 
        key_path
    ]

    try:
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            for file_path in files_to_zip:
                if os.path.exists(file_path):
                    filename = os.path.basename(file_path)
                    arcname = f"certs/{filename}" if filename.endswith(('.crt', '.key')) else filename
                    zipf.write(file_path, arcname)

        from flask import send_file
        return send_file(zip_filename, as_attachment=True, download_name=zip_filename)
    except Exception as e:
        return jsonify({'message': f'Error creating zip: {e}'}), 500

# --- Update your Global State at the top of server.py ---
# connected_clients = set()  <-- DELETE THIS

@app.route('/check-in', methods=['POST'])
def check_in():
    # 1. Identity Check (mTLS first, then JWT)
    user = verify_mtls_certificate()
    data = request.get_json(silent=True) or {}

    if not user:
        # Fallback for the Dashboard (JWT)
        user = data.get('hospital')
        if not user:
            token = request.headers.get('x-access-token')
            if token:
                try:
                    decoded = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
                    user = decoded['user']
                except: pass

    if not user:
        return jsonify({"message": "Identity verification failed"}), 401
    if is_node_revoked(user):
        audit_ledger.add_block(user, {"revoked": True}, "REVOKED_ACCESS_ATTEMPT")
        return jsonify({"message": f"Node {user} is REVOKED"}), 403

    model_id = data.get('model_id', 'brain_tumor_mri')
    if user in client_project_assignments and client_project_assignments[user] != model_id:
        return jsonify({"message": f"Node {user} is only authorized for {client_project_assignments[user]}"}), 403

    try:
        # 2. Extract Stats
        cpu_usage = data.get('cpu', 0)
        ram_usage = data.get('ram', 0)

        # 3. Update Global State
        client_address = data.get('client_url')
        if not client_address:
            # If client reported its incoming port or we deduce from request remote address
            reported_port = data.get('port')
            if reported_port:
                client_address = f"https://{request.remote_addr}:{reported_port}"

        if client_address:
            CLIENT_CONFIG[user] = client_address

        connected_clients[user] = {
            "cpu": cpu_usage,
            "ram": ram_usage,
            "client_url": CLIENT_CONFIG.get(user),
            "last_seen": datetime.datetime.now().strftime("%H:%M:%S")
        }

        # 🚨 THE FIX: Removed 'if float(cpu_usage) > 0'
        if cpu_usage and ram_usage:
            print(f"🏥 [NETWORK] {user} checked in! | CPU: {cpu_usage}% | RAM: {ram_usage}%", flush=True)
            
        # 4. Trigger Training if ready
        if len(connected_clients) >= CLIENTS_PER_ROUND and training_state["status"] == "WAITING_FOR_CLIENTS":
            print(f"🚀 Threshold met ({len(connected_clients)}/{CLIENTS_PER_ROUND})...", flush=True)
            threading.Thread(target=run_federated_training, daemon=True).start()
            
        return jsonify({"message": "Check-in successful."}), 200

    except Exception as e:
        print(f"❌ Check-in Crash: {str(e)}", flush=True)
        return jsonify({"message": "Internal Server Error"}), 500
    
CLIENTS_PER_ROUND = int(os.getenv("CLIENTS_PER_ROUND", 1))


@app.route('/start-training', methods=['POST'])
@token_required
def start_training_route(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({"message": "Unauthorized"}), 403
    params = request.json or {}
    global CLIENTS_PER_ROUND
    
    # 1. Update the required count from params (defaults to 1 so single client can train)
    CLIENTS_PER_ROUND = int(params.get('clients_per_round', 1))
    
    # 2. Get the model choice from the request (defaults to 'latest' to preserve old behavior)
    model_choice = params.get('model_choice', 'latest') 
    
    training_state.update({
        "status": "WAITING_FOR_CLIENTS", 
        "current_round": 0, 
        "total_rounds": params.get('total_rounds', 10),
        "accuracy_history": [], 
        "loss_history": [],
        "distance_history": [],
        "distance_history": [],
        "precision_history": [],  # <-- NEW
        "recall_history": [],     # <-- NEW
        "f1_history": [],
        "selected_model": model_choice  # <-- Save the choice here so the thread can see it
    })
    detailed_logs.clear() 
    print(f"Admin initiated training. Minimum clients: {CLIENTS_PER_ROUND} | Model: {model_choice}")
    
    if len(connected_clients) >= CLIENTS_PER_ROUND:
        threading.Thread(target=run_federated_training).start()
        
    return jsonify({"message": f"Training initiated. Waiting for {CLIENTS_PER_ROUND} clients."})

@app.route('/training-status', methods=['GET'])
def training_status():
    status = training_state.copy()
    status['connected_clients'] = list(connected_clients)
    status['queue_depth'] = update_queue.qsize()
    return jsonify(status)

@app.route('/get-global-model', methods=['GET'])
def get_global_model():
    """Allows hospital clients to fetch the latest global model for their assigned disease."""
    global global_model
    user = verify_mtls_certificate()
    model_id = request.args.get('model_id', 'brain_tumor_mri')
    if user and is_node_revoked(user):
        audit_ledger.add_block(user, {"revoked": True}, "REVOKED_ACCESS_ATTEMPT")
        return jsonify({"message": f"Node {user} is REVOKED"}), 403
    if user and user in client_project_assignments and client_project_assignments[user] != model_id:
        return jsonify({"message": f"Node {user} is not authorized for {model_id}"}), 403

    target_model = get_model_for_id(model_id)
    lock = model_locks.get(model_id, aggregation_lock)
    with lock:
        # Use FP16 dictionary to keep memory and transfer footprint minimal
        model_state = target_model.state_dict()
        fp16_state = {k: v.half() if v.is_floating_point() else v for k, v in model_state.items()}
        
        buffer = io.BytesIO()
        torch.save(fp16_state, buffer, _use_new_zipfile_serialization=False)
        buffer.seek(0)
    
    from flask import send_file
    return send_file(
        buffer,
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="global_model.pth"
    )

@app.route('/submit-update', methods=['POST'])
def submit_update():
    """High-concurrency Asynchronous/Any-time update submission endpoint for hospitals."""
    user = verify_mtls_certificate()

    # Support multipart/form-data binary upload OR json fallback
    weights_file = request.files.get('weights_file')
    if weights_file:
        data = request.form
    else:
        data = request.get_json(silent=True) or {}

    if not user:
        user = data.get('hospital')
        if not user:
            token = request.headers.get('x-access-token')
            if token:
                try:
                    decoded = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
                    user = decoded.get('user')
                except Exception:
                    pass

    if not user:
        return jsonify({"message": "Unauthorized"}), 401
    if is_node_revoked(user):
        audit_ledger.add_block(user, {"revoked": True}, "REVOKED_ACCESS_ATTEMPT")
        return jsonify({"message": f"Node {user} is REVOKED"}), 403

    model_id = data.get('model_id', 'brain_tumor_mri')
    if user in client_project_assignments and client_project_assignments[user] != model_id:
        return jsonify({"message": f"Node {user} is only authorized for {client_project_assignments[user]}"}), 403

    try:
        if weights_file:
            buffer = io.BytesIO(weights_file.read())
            weights = torch.load(buffer, map_location='cpu')
            buffer.close()
            del buffer
        elif 'weights_chunks' in data:
            weights = decode_weights_chunks(data['weights_chunks'])
        else:
            return jsonify({"error": "No model weights provided"}), 400

        # Convert half-precision back to float if necessary
        weights = {k: v.float() if v.dtype == torch.float16 else v for k, v in weights.items()}

        loss = float(data.get('loss', 0.0))
        acc = float(data.get('accuracy', 0.0))

        # Enqueue the verified update into the asynchronous aggregation pipeline
        update_queue.put({
            'user': user,
            'weights': weights,
            'loss': loss,
            'accuracy': acc,
            'timestamp': time.time()
        })

        queue_len = update_queue.qsize()
        print(f"📥 [ASYNC QUEUE] Update queued from {user} (Loss: {loss:.4f}, Acc: {acc:.2f}%). Pending in queue: {queue_len}")

        return jsonify({
            "message": f"Update from {user} accepted and queued for batch aggregation.",
            "status": "queued",
            "queue_depth": queue_len,
            "current_round": training_state.get("current_round", 0)
        }), 200
    except Exception as e:
        print(f"❌ Error queuing update from {user}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/audit-log', methods=['GET'])
@token_required
def get_audit_log_json(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    logs = [{
        "index": b.index, "timestamp": datetime.datetime.fromtimestamp(b.timestamp).strftime('%H:%M:%S'),
        "client": b.client_id, "hash": b.hash, "short_hash": b.hash[:10]+"...",
        "status": b.status
    } for b in audit_ledger.chain]
    return jsonify(logs)

@app.route('/admin/verify-integrity', methods=['GET'])
@token_required
def verify_integrity(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    return jsonify({'status': 'SECURE', 'message': '✅ Integrity Verified'}) if audit_ledger.is_chain_valid() else jsonify({'status': 'COMPROMISED', 'message': '❌ CRITICAL: Tampering Detected!'})

@app.route('/admin/detailed-logs', methods=['GET'])
@token_required
def get_detailed_logs(token_data):
    if token_data['role'] != 'ADMIN': return jsonify({'message': 'Access Denied'}), 403
    return jsonify(detailed_logs)


@app.route('/predict', methods=['POST'])
@token_required
def predict_image(token_data):
    file = request.files.get('image')
    selected_model = request.form.get('version')  

    models_folder = "model"
    os.makedirs(models_folder, exist_ok=True)
    saved_models = []
    for f in os.listdir(models_folder):
        if f.endswith(".pth"):
            saved_models.append({"filename": f})
    if not saved_models and grid_fs is not None:
        for grid_out in grid_fs.find().sort("uploadDate", -1):
            local_p = os.path.join(models_folder, grid_out.filename)
            with open(local_p, "wb") as out_f:
                out_f.write(grid_out.read())
            saved_models.append({"filename": grid_out.filename})
    saved_models = sorted(saved_models, key=lambda x: x["filename"])  

    if not file:
        return jsonify({"model": saved_models})

    img = Image.open(file).convert('RGB')
    model_id = request.form.get('model_id', 'brain_tumor_mri')

    # Supervised Modality Gatekeeper: verify Brain MRI vs Other images
    if model_id == 'brain_tumor_mri':
        arr = np.asarray(img, dtype=np.float32)
        # Brain MRIs have near-grayscale channels (low inter-channel color saturation)
        channel_diff = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])))
        if channel_diff > 28.0:
            return jsonify({
                'prediction': 'NOT_BRAIN_MRI (Other Image / Domain)',
                'confidence': 0.0,
                'is_ood': True,
                'model_used': 'ModalityGatekeeper',
                'available_models': saved_models,
            })
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = transform(img).unsqueeze(0).to(device)
    print(selected_model,"hasnhiifs")
    if selected_model:
        model_path = os.path.join(models_folder, selected_model)
    elif saved_models:
        model_path = os.path.join(models_folder, saved_models[-1]['filename']) # Use latest
    else:
        return jsonify({'message': 'No trained models available'}), 400

    gc.collect()
    model = global_model
    model.to(device)
    try:
        state = torch.load(model_path, map_location=device)
        state = {k: v.float() if v.dtype == torch.float16 else v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        del state
        gc.collect()
    except Exception:
        return jsonify({'message': 'Model loading failed'}), 500

    # Monte Carlo Dropout (3 stochastic forward passes for 512MB RAM) + Energy-Based OOD
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

    mc_probs = []
    mc_logits = []
    with torch.no_grad():
        for _ in range(3):
            logits = model(img)
            mc_logits.append(logits)
            mc_probs.append(torch.softmax(logits, dim=1))

    stacked_probs = torch.stack(mc_probs, dim=0)
    mean_probs = stacked_probs.mean(dim=0)
    std_probs = stacked_probs.std(dim=0)
    mean_logits = torch.stack(mc_logits, dim=0).mean(dim=0)

    conf, pred_idx = torch.max(mean_probs, dim=1)
    uncertainty_std = std_probs[0, pred_idx.item()].item()
    energy_score = float(-torch.logsumexp(mean_logits, dim=1).item())
    is_ood = conf.item() < 0.55 or energy_score > -2.0

    classes = ['glioma_tumor','meningioma_tumor','no_tumor','pituitary_tumor']
    prediction = "OUT_OF_DISTRIBUTION" if is_ood else classes[pred_idx.item()]

    return jsonify({
        'prediction': prediction,
        'confidence': round(conf.item(), 4),
        'uncertainty_std': round(uncertainty_std, 4),
        'energy_score': round(energy_score, 4),
        'is_ood': is_ood,
        'model_used': os.path.basename(model_path),
        'available_models': saved_models
    })

@app.route('/explain', methods=['POST'])
def explain_prediction():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        img_bytes = file.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        input_tensor = transform(pil_img).unsqueeze(0).to(device)
        rgb_img = np.array(pil_img.resize((224, 224)))
        rgb_img = np.float32(rgb_img) / 255

        target_layers = [global_model.conv_layers[-1]]
        try:
            cam = GradCAMPlusPlus(model=global_model, target_layers=target_layers)
        except Exception:
            cam = GradCAM(model=global_model, target_layers=target_layers)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        
        pil_viz = Image.fromarray(visualization)
        buff = io.BytesIO()
        pil_viz.save(buff, format="JPEG")
        img_str = base64.b64encode(buff.getvalue()).decode("utf-8")
        
        return jsonify({'status': 'success', 'xai_image': f"data:image/jpeg;base64,{img_str}"})

    except Exception as e:
        print(f"XAI Error: {e}")
        return jsonify({'error': str(e)}), 500
    
@app.route('/admin/models', methods=['GET'])
def list_disease_models():
    """Returns all registered disease/cancer models and their metadata."""
    catalog = []
    for mid, cfg in MODEL_REGISTRY.items():
        catalog.append({
            "model_id": mid,
            "display_name": cfg["display_name"],
            "modality": cfg["modality"],
            "arch": cfg.get("arch", "densenet121"),
            "image_size": cfg.get("image_size", 224),
            "classes": cfg["classes"],
            "current_round": model_rounds.get(mid, 0),
            "status": "ACTIVE",
        })
    return jsonify(catalog)


@app.route('/admin/models', methods=['POST'])
@token_required
def register_disease_model(token_data):
    """Registers and initializes a new cancer/disease model."""
    if token_data['role'] != 'ADMIN':
        return jsonify({'message': 'Access Denied'}), 403
    data = request.json or {}
    mid = (data.get('model_id') or '').strip()
    if not mid:
        return jsonify({'message': 'model_id is required'}), 400
    MODEL_REGISTRY[mid] = {
        "display_name": data.get('display_name', mid),
        "modality": data.get('modality', 'Medical Imaging'),
        "arch": data.get('arch', 'densenet121'),
        "in_channels": 3,
        "image_size": int(data.get('image_size', 224)),
        "classes": data.get('classes', ["class_0", "class_1"]),
    }
    global_models[mid] = create_model(mid)
    model_locks[mid] = threading.Lock()
    model_rounds[mid] = 0
    return jsonify({"message": f"Model {mid} registered successfully", "model_id": mid}), 201


@app.route('/admin/client-assignments', methods=['GET'])
def get_client_assignments():
    return jsonify(client_project_assignments)


@app.route('/admin/assign-client-project', methods=['POST'])
@token_required
def assign_client_project(token_data):
    if token_data['role'] != 'ADMIN':
        return jsonify({'message': 'Access Denied'}), 403
    data = request.json or {}
    username = (data.get('username') or '').strip()
    model_id = (data.get('model_id') or 'brain_tumor_mri').strip()
    if not username:
        return jsonify({'message': 'username is required'}), 400
    user_record = get_user_from_db(username)
    if not user_record:
        return jsonify({'message': f'Client "{username}" does not exist'}), 404
    client_project_assignments[username] = model_id
    return jsonify({'message': f'Assigned {username} to {model_id}', 'assignments': client_project_assignments})


@app.route('/admin/rollback', methods=['POST'])
@token_required
def rollback_model(token_data):
    """Restores global_model to a previously saved .pth checkpoint."""
    global global_model
    if token_data['role'] != 'ADMIN':
        return jsonify({'message': 'Access Denied'}), 403
    data = request.json or {}
    version = data.get('version')
    if not version:
        return jsonify({'message': 'Missing model version filename'}), 400
    model_path = os.path.join("model", os.path.basename(version))
    if not os.path.exists(model_path):
        return jsonify({'message': f'Checkpoint {version} not found'}), 404
    with aggregation_lock:
        global_model.load_state_dict(torch.load(model_path, map_location=device))
    return jsonify({'message': f'Rolled back global model to {version}'})


@app.route('/admin/refresh-chain', methods=['POST'])
@token_required
def refresh_chain_route(token_data):
    if token_data['role'] != 'ADMIN': 
        return jsonify({'message': 'Access Denied'}), 403

    try:
        audit_ledger.refresh_chain() 
        return jsonify({'message': '✅ Blockchain successfully reloaded from Database!'})
    except Exception as e:
        return jsonify({'message': f'Error refreshing: {str(e)}'}), 500
    
@app.route('/verify-node/<username>', methods=['GET'])
def verify_node(username):
    # This route allows clients to check if they are authorized before booting up
    user_info = get_user_from_db(username)
    
    if user_info and user_info.get('status') == 'APPROVED':
        return jsonify({"message": "Authorized"}), 200
    else:
        return jsonify({"message": "Revoked or Unauthorized"}), 403
@app.route('/che', methods=['GET'])
def che():
    return jsonify({"message": "Authorized"}), 200
def print_model_summary(model):
    # 1. Count trainable parameters (Weights/Biases)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 2. Count total (Params + BatchNorm Buffers)
    all_params = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    
    # 3. Calculate the difference
    non_trainable_params = all_params - trainable_params
    
    # 4. Convert to MB (float32 = 4 bytes)
    total_size_mb = (all_params * 4) / (1024**2)
    trainable_size_mb = (trainable_params * 4) / (1024**2)
    non_trainable_size_mb = (non_trainable_params * 4) / (1024**2)

    # 5. Determine unit for non-trainable display
    if non_trainable_size_mb < 1:
        non_trainable_display = f"{(non_trainable_params * 4) / 1024:.2f} KB"
    else:
        non_trainable_display = f"{non_trainable_size_mb:.2f} MB"

    # 6. Print the summary
    print("\n" + "="*35)
    print("      MODEL ARCHITECTURE STATS")
    print("="*35)
    print(f"Total params:         {all_params:,} ({total_size_mb:.2f} MB)")
    print(f"Trainable params:     {trainable_params:,} ({trainable_size_mb:.2f} MB)")
    print(f"Non-trainable params: {non_trainable_params:,} ({non_trainable_display})")
    print("="*35 + "\n")

def run_federated_training():
    global training_state, global_model
    print("✅ Starting federated training...")
    
    if not audit_ledger.is_chain_valid():
        print("🛑 SECURITY LOCKDOWN: Cannot start training. Ledger is compromised!")
        return jsonify({
            "status": "COMPROMISED", 
            "message": "SECURITY LOCKDOWN: Blockchain integrity failed. Training halted to protect AI model."
        }), 403

    # --- NEW MODEL SELECTION LOGIC ---
    model_choice = training_state.get('selected_model', 'latest')
    
    if model_choice == "new":
        print("✨ Starting from scratch: Initializing a completely NEW global model.")
        global_model = BrainTumorCNN().to(device) # Wipes out old weights
    else:
        if os.path.exists("model"):
            saved_files = sorted([f for f in os.listdir("model") if f.endswith(".pth")])
            if saved_files:
                try:
                    file_to_load = saved_files[-1] # Default to the latest model
                    
                    # If the admin requested a specific file, check if it exists
                    if model_choice != 'latest' and model_choice in saved_files:
                        file_to_load = model_choice
                        
                    global_model.load_state_dict(torch.load(os.path.join("model", file_to_load), map_location=device))
                    print(f"🔄 Resumed from: {file_to_load}")
                except Exception as e:
                    print(f"❌ Failed to load {file_to_load}: {e}")
                    print("⚠️ Falling back to a completely new model.")
                    global_model = BrainTumorCNN().to(device)
    
    print_model_summary(global_model)

    training_state['status'] = 'TRAINING'
    os.makedirs("model", exist_ok=True)

    for r in range(training_state["total_rounds"]):
        training_state['current_round'] = r + 1
        print(f"\n--- Round {r+1} ---")

        if len(connected_clients) < CLIENTS_PER_ROUND: continue

        available_hospital_names = list(connected_clients.keys())
        if len(available_hospital_names) < CLIENTS_PER_ROUND:
            return # Not enough clients
        selected_clients = random.sample(available_hospital_names, CLIENTS_PER_ROUND)
        encoded_chunks = encode_weights_chunks(global_model)
        client_updates = []
        client_losses = []
        client_accuracies = []

        for client_user in selected_clients:
            client_url = CLIENT_CONFIG.get(client_user)
            try:
                # Inside run_federated_training

                print(f"📡 Sending model to {client_user}...")
                response = requests.post(
                    f"{client_url}/train", 
                    json={'weights_chunks': encoded_chunks}, 
                    timeout=1800,
                    cert=('certs/server.crt', 'certs/server.key'),
                    verify='certs/server_ca.crt' 
                )
                # Note: If you get a "Hostname mismatch" error, ensure the client_url 
                # matches the CN (Common Name) you gave the hospital during registration.
            
                if response.status_code == 200:
                    data = response.json()
                    weights = decode_weights_chunks(data['weights_chunks'])
                    client_updates.append({'id': client_user, 'weights': weights})
                    client_losses.append(data.get('loss', 0))
                    client_accuracies.append(data.get('accuracy', 0))
                    print(f"✅ Received update from {client_user}")
            except requests.exceptions.SSLError as e:
                print(f"🔐 SSL Verification Failed for {client_user}: {e}")
            except Exception as e:
                print(f"❌ Connection Failed to {client_user}: {e}")

        if not client_updates: continue

        safe_weights = aggregate_securely(global_model, client_updates, audit_ledger)
        global_model.load_state_dict(safe_weights)

        avg_loss = sum(client_losses) / len(client_losses)
        avg_acc = sum(client_accuracies) / len(client_accuracies)
        training_state["loss_history"].append(avg_loss)
        
        # Inside run_federated_training loop, after evaluate_model call:
        test_acc, test_prec, test_rec, test_f1, report = evaluate_model(global_model, test_loader)

        # Print the pretty table you requested
        print("\n--- Final Classification Report ---")
        print(report)
        print("-----------------------------------\n")

        # Save to global state as usual
        # ... etc
        # Save to global state
        training_state["accuracy_history"].append(test_acc)
        training_state["precision_history"].append(test_prec)
        training_state["recall_history"].append(test_rec)
        training_state["f1_history"].append(test_f1)
        
        print(f"🏁 Round {r+1} Complete | Acc: {test_acc:.2f}% | Prec: {test_prec:.2f}% | Rec: {test_rec:.2f}% | F1: {test_f1:.2f}%")

        torch.save(global_model.state_dict(), f"model/global_model_v{r+1}_acc_{test_acc:.2f}.pth")
        
        del client_updates
        torch.cuda.empty_cache()
        gc.collect()

    training_state['status'] = 'Completed'
    connected_clients.clear()
    print("🏥 Training Completed.")

# ==============================================================================
# 🏥 HOSPITAL MANAGEMENT: OP TICKETING, DOCTORS & DAILY TASKS
# ==============================================================================
HOSPITAL_DOCTORS = [
    {"id": "doc_1", "name": "Dr. A. Menon", "department": "Oncology", "prefix": "ONC", "room": "OP-101", "shift": "09:00 - 17:00", "max_tokens": 30, "is_available_today": True},
    {"id": "doc_2", "name": "Dr. R. Nair", "department": "Neurology", "prefix": "NEU", "room": "OP-204", "shift": "09:30 - 16:30", "max_tokens": 25, "is_available_today": True},
    {"id": "doc_3", "name": "Dr. S. Iyer", "department": "Pulmonology", "prefix": "PUL", "room": "OP-108", "shift": "10:00 - 18:00", "max_tokens": 30, "is_available_today": True},
]
ENABLE_HOSPITAL_FEATURES = os.getenv("ENABLE_HOSPITAL_FEATURES", "false").lower() == "true"

@app.before_request
def gate_hospital_features():
    if request.path.startswith("/api/patient/") or request.path.startswith("/api/op/") or request.path.startswith("/api/tasks"):
        if not ENABLE_HOSPITAL_FEATURES:
            return jsonify({"message": "Hospital OP & Task features are disabled (set ENABLE_HOSPITAL_FEATURES=true)"}), 403
OP_TOKENS = []
OP_COUNTERS = {"ONC": 1, "NEU": 1, "PUL": 1}
DAILY_TASKS = [
    {"id": 1, "title": "Review pending MRI scans", "category": "Lab Reviews", "priority": "HIGH", "patient_ref": "ONC-001", "completed": False},
    {"id": 2, "title": "Verify FL Round 1 checkpoints", "category": "FL Rounds", "priority": "MEDIUM", "patient_ref": "", "completed": False},
]


@app.route('/api/patient/doctors', methods=['GET'])
def api_patient_doctors():
    result = []
    for doc in HOSPITAL_DOCTORS:
        active_cnt = sum(1 for t in OP_TOKENS if t["doctor_id"] == doc["id"] and t["status"] != "COMPLETED")
        result.append({**doc, "active_tokens": active_cnt})
    return jsonify(result)


@app.route('/api/patient/book-op', methods=['POST'])
def api_patient_book_op():
    data = request.json or {}
    token = request.headers.get('x-access-token')
    patient_id = data.get("patient_id") or "guest_patient"
    if token and token != "GUEST_PATIENT_TOKEN":
        try:
            decoded = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
            patient_id = data.get("patient_id") or decoded.get("user") or patient_id
        except Exception:
            pass
    doc_id = data.get("doctor_id", "doc_1")
    doc = next((d for d in HOSPITAL_DOCTORS if d["id"] == doc_id), HOSPITAL_DOCTORS[0])
    prefix = doc["prefix"]
    num = OP_COUNTERS.get(prefix, 1)
    OP_COUNTERS[prefix] = num + 1
    token_str = f"{prefix}-{num:03d}"
    entry = {
        "token": token_str,
        "patient_id": patient_id,
        "doctor_id": doc["id"],
        "doctor_name": doc["name"],
        "department": doc["department"],
        "room": doc["room"],
        "date": data.get("date", datetime.date.today().isoformat()),
        "slot": data.get("slot", "Morning"),
        "status": "BOOKED",
        "clinical_notes": "",
    }
    OP_TOKENS.append(entry)
    return jsonify(entry), 201


@app.route('/api/patient/my-tokens', methods=['GET'])
def api_patient_my_tokens():
    token = request.headers.get('x-access-token')
    uid = request.args.get("patient_id") or "guest_patient"
    if token and token != "GUEST_PATIENT_TOKEN":
        try:
            decoded = jwt.decode(token, app.config['SECRET_KEY'], algorithms=["HS256"])
            uid = decoded.get("user") or uid
        except Exception:
            pass
    mine = [t for t in OP_TOKENS if t["patient_id"] == uid]
    return jsonify(mine)


@app.route('/api/op/queue', methods=['GET'])
@require_roles('RECEPTIONIST', 'DOCTOR', 'HOSPITAL_ADMIN')
def api_op_queue(token_data):
    return jsonify(OP_TOKENS)


@app.route('/api/op/advance-token', methods=['POST'])
@require_roles('RECEPTIONIST', 'DOCTOR', 'HOSPITAL_ADMIN')
def api_op_advance_token(token_data):
    data = request.json or {}
    tok = data.get("token")
    order = ["BOOKED", "CHECKED_IN", "IN_CONSULTATION", "COMPLETED"]
    for item in OP_TOKENS:
        if item["token"] == tok:
            idx = order.index(item["status"]) if item["status"] in order else 0
            item["status"] = order[min(idx + 1, len(order) - 1)]
            return jsonify(item)
    return jsonify({"message": "Token not found"}), 404


@app.route('/api/op/doctor-availability', methods=['POST'])
@require_roles('RECEPTIONIST', 'DOCTOR', 'HOSPITAL_ADMIN')
def api_op_doctor_availability(token_data):
    data = request.json or {}
    doc_id = data.get("doctor_id")
    for doc in HOSPITAL_DOCTORS:
        if doc["id"] == doc_id:
            doc["is_available_today"] = not doc["is_available_today"]
            return jsonify(doc)
    return jsonify({"message": "Doctor not found"}), 404


@app.route('/api/op/clinical-notes', methods=['POST'])
@require_roles('DOCTOR', 'HOSPITAL_ADMIN')
def api_op_clinical_notes(token_data):
    data = request.json or {}
    tok = data.get("token")
    for item in OP_TOKENS:
        if item["token"] == tok:
            item["clinical_notes"] = data.get("notes", "")
            return jsonify(item)
    return jsonify({"message": "Token not found"}), 404


@app.route('/api/tasks', methods=['GET', 'POST'])
@require_roles('RECEPTIONIST', 'DOCTOR', 'HOSPITAL_ADMIN')
def api_tasks(token_data):
    if request.method == 'GET':
        return jsonify(DAILY_TASKS)
    data = request.json or {}
    new_task = {
        "id": (max([t["id"] for t in DAILY_TASKS]) + 1) if DAILY_TASKS else 1,
        "title": data.get("title", "Untitled Task"),
        "category": data.get("category", "OP Follow-ups"),
        "priority": data.get("priority", "MEDIUM"),
        "patient_ref": data.get("patient_ref", ""),
        "completed": False,
    }
    DAILY_TASKS.append(new_task)
    return jsonify(new_task), 201


@app.route('/api/tasks/<int:task_id>/toggle', methods=['PATCH'])
@require_roles('RECEPTIONIST', 'DOCTOR', 'HOSPITAL_ADMIN')
def api_toggle_task(token_data, task_id):
    for t in DAILY_TASKS:
        if t["id"] == task_id:
            t["completed"] = not t["completed"]
            return jsonify(t)
    return jsonify({"message": "Task not found"}), 404


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    use_ssl = os.getenv('USE_SSL', 'false').lower() == 'true'

    if use_ssl and os.path.exists('certs/server.crt') and os.path.exists('certs/server.key'):
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.load_cert_chain(certfile='certs/server.crt', keyfile='certs/server.key')
        if os.path.exists('certs/server_ca.crt'):
            context.load_verify_locations(cafile='certs/server_ca.crt')
        context.verify_mode = ssl.CERT_OPTIONAL 
        print(f"🛡️ Hybrid Security Active: mTLS for Nodes, JWT for Browsers on port {port}")
        app.run(host='0.0.0.0', port=port, ssl_context=context)
    else:
        print(f"🚀 Cloud Production Mode: Listening on port {port} (TLS terminated by Cloud Provider)")
        app.run(host='0.0.0.0', port=port)