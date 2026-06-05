CREATE DATABASE IF NOT EXISTS ai_resume_screening;
USE ai_resume_screening;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('admin','hr','candidate','customer') DEFAULT 'candidate',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    candidate_name VARCHAR(150),
    skills TEXT,
    experience_years INT,
    education VARCHAR(120),
    certifications TEXT,
    job_role VARCHAR(120),
    salary_expectation INT,
    projects_count INT,
    ai_score INT,
    prediction VARCHAR(50),
    confidence FLOAT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);
