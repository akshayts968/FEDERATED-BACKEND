CREATE TABLE IF NOT EXISTS disease_models (
    model_id VARCHAR(64) PRIMARY KEY,
    display_name VARCHAR(128) NOT NULL,
    modality VARCHAR(64) NOT NULL,
    arch VARCHAR(64) DEFAULT 'densenet121',
    image_size INT DEFAULT 224,
    classes_json JSON NOT NULL,
    active_checkpoint VARCHAR(255) DEFAULT NULL,
    current_round INT DEFAULT 0,
    latest_accuracy FLOAT DEFAULT 0.0,
    status VARCHAR(32) DEFAULT 'ACTIVE',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
