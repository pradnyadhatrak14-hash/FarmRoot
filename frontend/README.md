# FARMROOT - EMPOWERING RURAL VOICES
(Formerly Farm Inventory Management System)

Full-stack farm marketplace and inventory platform with role-based dashboards (Admin, Farmer, User), secure ordering flow, and AI-based crop leaf disease detection.

## Key Features

### Admin
- Farmer approval workflow
- Product and user management
- Analytics dashboard

### Farmer
- Add and manage products
- Inventory logs and stock control
- Order status management

### User
- Browse, cart, checkout, and order tracking
- Online payment + COD support
- Crop Leaf Analysis using AI

### Crop Leaf Analysis
- Upload crop leaf image from UI
- Next.js API route proxies request to Flask service
- TensorFlow model returns:
    - disease label
    - confidence
    - severity
    - treatment suggestion

## Tech Stack
- Frontend: Next.js (App Router), React, TailwindCSS
- Main Backend: Next.js API Routes, Node.js
- ML Backend: Flask, TensorFlow, NumPy, Pillow
- Database: MongoDB
- Payments: Razorpay

## Prerequisites
- Node.js 18+
- Python 3.11.x (recommended for TensorFlow 2.18)
- MongoDB (local or Atlas)

## Environment Variables

Create `.env` in project root:

```env
# Database
MONGO_URI=mongodb://localhost:27017/agrifood-mern

# Auth
JWT_SECRET=your_jwt_secret

# Default Admin
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=admin123

# Razorpay (optional)
RAZORPAY_KEY_ID=your_razorpay_key_id
NEXT_PUBLIC_RAZORPAY_KEY_ID=your_razorpay_key_id
RAZORPAY_KEY_SECRET=your_razorpay_key_secret
```
## Installation

```bash
npm install
```

## Run Project (Recommended)

Open two terminals in project root.

### Terminal 1: Start Crop Leaf API (Flask)

```bash
python -m venv .venv311
.venv311\Scripts\activate
pip install -r requirements.txt
python crop_disease_api.py
```

Flask runs on `http://localhost:5001`.

Health check:

```bash
curl http://localhost:5001/health
```

### Terminal 2: Start Next.js App

```bash
npm run dev
```

Open app URL shown in terminal (usually `http://localhost:3000` or `http://localhost:3001`).

Navigate to User -> Crop Leaf Analysis.

## API Flow for Crop Leaf Analysis

1. UI sends image to `POST /api/crop-disease`
2. Next.js route forwards to Flask `POST http://localhost:5001/predict`
3. Flask model returns disease prediction JSON
4. UI renders confidence, severity, description, and treatment

## Quick Verification Commands

Test Flask direct prediction:

```bash
curl -X POST -F "image=@image.png" http://localhost:5001/predict
```

Test Next.js proxy endpoint (replace port if needed):

```bash
curl -X POST -F "image=@image.png" http://localhost:3000/api/crop-disease
```

## Notes
- Keep Flask API running while using Crop Leaf Analysis.
- If port 3000 is busy, Next.js auto-switches to another port.
- If prediction fails, verify Python version is 3.11 and requirements are installed in active venv.

## Default Admin Login
- Email: `admin@example.com`
- Password: `admin123`
