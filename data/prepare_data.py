"""
Dataset Preparation & Cleaning Pipeline for IntelliShop.

Transparency Note:
- All bundled CSVs and demo users are clearly labelled synthetic datasets created
  for local hackathon demonstration on CPU.
- Grocery items and co-purchase baskets are inspired by the public Instacart
  Market Basket Analysis taxonomy; multi-category items extend the platform
  across Electronics, Fashion, Footwear, Home & Kitchen, and Accessories.
- Pandas is used to clean missing values, remove duplicates, validate types,
  and prepare normalized CSVs ready for SQLite and Scikit-learn.
"""

from __future__ import annotations

import base64
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from database.db import (
    INTERACTION_WEIGHTS,
    create_user,
    get_connection,
    get_user_by_email,
    init_db,
    save_user_onboarding,
    set_engine_state,
    upsert_products_df,
)

DATA_DIR = Path(__file__).resolve().parent
PRODUCTS_CSV = DATA_DIR / "products.csv"
INTERACTIONS_CSV = DATA_DIR / "interactions.csv"

IMAGES_DIR = DATA_DIR / "images"

CATEGORY_FALLBACK_SKU: dict[str, str] = {
    "Grocery": "GRO-001",
    "Electronics": "ELE-001",
    "Fashion": "FAS-001",
    "Footwear": "FTW-001",
    "Home & Kitchen": "HOM-001",
    "Accessories": "ACC-001",
    "Beauty & Wellness": "BEA-001",
    "Toys & Stationery": "TOY-001",
    "Pet Supplies": "PET-001",
    "Sports & Fitness": "SPT-001",
    "Puja Store": "PUJ-001",
}


def resolve_product_image(sku: str, category: str) -> str:
    """Return relative path to the verified local JPEG photograph for this SKU."""
    candidate = IMAGES_DIR / f"{sku}.jpg"
    if candidate.exists():
        return f"data/images/{sku}.jpg"
    fallback_sku = CATEGORY_FALLBACK_SKU.get(category, "GRO-001")
    fallback_path = IMAGES_DIR / f"{fallback_sku}.jpg"
    if fallback_path.exists():
        return f"data/images/{fallback_sku}.jpg"
    return f"data/images/{sku}.jpg"


def _raw_product_catalog() -> list[dict[str, Any]]:
    """
    Return clearly labelled Sample Demo Catalogue across 11 categories and Indian/global brands.
    Note: Ratings, review counts, discounts, and live stock are omitted (None) when not
    fetched from an official API/feed—never fabricated.
    """
    grocery_source = "Sample Demo Catalogue (Instacart-Inspired Grocery Taxonomy)"
    ext_source = "Sample Demo Catalogue (Multi-Category Demo)"

    # Grocery (32 items) — Subcategories: Fresh Vegetables, Fresh Fruits, Dairy, Bread & Eggs,
    # Atta, Rice & Dal, Masalas, Oils & Ghee, Snacks & Drinks
    grocery_items = [
        ("GRO-001", "Artisan Sourdough Loaf", "Dairy, Bread & Eggs", "Britannia", "SB-400", 180.0,
         "Slow-fermented crusty sourdough bread loaf suitable for breakfast toast.",
         "sourdough bread bakery breakfast toast"),
        ("GRO-002", "Pasteurised Table Butter 500g", "Dairy, Bread & Eggs", "Amul", "AM-BTR500", 275.0,
         "Salted dairy butter pack ideal for toast, parathas, and baking.",
         "butter dairy spread breakfast bread toast amul"),
        ("GRO-003", "Mixed Fruit & Strawberry Jam 500g", "Snacks & Drinks", "Dabur", "DB-JAM500", 185.0,
         "Sweet fruit spread made for morning bread toast and snacks.",
         "jam strawberry spread breakfast bread toast"),
        ("GRO-004", "Full Cream Fresh Milk 1L", "Dairy, Bread & Eggs", "Mother Dairy", "MD-MLK1L", 68.0,
         "Pasteurised full cream milk pouch for daily tea, coffee, and cereal.",
         "milk dairy coffee tea breakfast mother dairy"),
        ("GRO-005", "Farm Fresh Brown Eggs 12-Pack", "Dairy, Bread & Eggs", "Mother Dairy", "MD-EGG12", 145.0,
         "Pack of 12 protein-rich brown eggs for breakfast and baking.",
         "eggs protein breakfast omelette baking"),
        ("GRO-006", "Roasted Arabica Coffee Beans 250g", "Snacks & Drinks", "Tata Sampann", "TS-COF250", 499.0,
         "Medium-roast whole coffee beans for filter and espresso brewing.",
         "coffee beans morning brew caffeine"),
        ("GRO-007", "Fresh Hass Avocados (2 pcs)", "Fresh Fruits", "Mother Dairy", "FR-AVO2", 299.0,
         "Ripe Hass avocados suitable for salads, smoothies, and toast.",
         "avocado fresh fruits produce healthy salad"),
        ("GRO-008", "Aged Basmati Rice 5kg", "Atta, Rice & Dal", "Tata Sampann", "TS-RICE5K", 599.0,
         "Long-grain aged basmati rice for biryani and everyday meals.",
         "rice basmati grains atta rice dal tata sampann"),
        ("GRO-009", "Cold-Pressed Extra Virgin Olive Oil 1L", "Oils & Ghee", "Dabur", "DB-OLV1L", 899.0,
         "First cold-pressed olive oil for Mediterranean cooking and salads.",
         "olive oil oils ghee cooking kitchen"),
        ("GRO-010", "High-Protein Greek Yogurt 400g", "Dairy, Bread & Eggs", "Amul", "AM-YOG400", 140.0,
         "Thick strained plain yogurt for bowls, dips, and smoothies.",
         "yogurt protein breakfast dairy amul"),
        ("GRO-011", "Fresh Robusta Bananas (6 pcs)", "Fresh Fruits", "Mother Dairy", "FR-BAN6", 55.0,
         "Naturally sweet yellow bananas rich in potassium.",
         "bananas fresh fruits smoothie breakfast"),
        ("GRO-012", "Crunchy Honey Almond Granola 450g", "Snacks & Drinks", "Britannia", "BR-GRN450", 285.0,
         "Baked oat clusters with honey and sliced almonds for breakfast.",
         "granola oats breakfast yogurt milk honey"),
        ("GRO-013", "Creamy Roasted Peanut Butter 500g", "Snacks & Drinks", "Dabur", "DB-PB500", 225.0,
         "Smooth roasted peanut spread for sandwiches and smoothies.",
         "peanut butter protein bread banana snack"),
        ("GRO-014", "Japanese Matcha & Green Tea 25 Bags", "Snacks & Drinks", "Tata Sampann", "TS-TEA25", 290.0,
         "Antioxidant green tea bags blended with matcha leaf.",
         "green tea matcha beverage wellness"),
        ("GRO-015", "Dark Chocolate Sea Salt Bar 100g", "Snacks & Drinks", "Amul", "AM-DC100", 150.0,
         "Rich 70% dark cocoa chocolate bar with a hint of sea salt.",
         "dark chocolate snack dessert amul"),
        ("GRO-016", "Durum Wheat Spaghetti Pasta 500g", "Atta, Rice & Dal", "Tata Sampann", "TS-PST500", 160.0,
         "Italian-style durum wheat spaghetti noodles.",
         "pasta spaghetti dinner pantry"),
        ("GRO-017", "Tomato Basil Pasta Sauce 400g", "Masalas", "Haldiram's", "HD-SAU400", 220.0,
         "Simmered tomato sauce seasoned with basil and garlic.",
         "marinara tomato sauce pasta dinner"),
        ("GRO-018", "Aged Parmesan Cheese Block 200g", "Dairy, Bread & Eggs", "Amul", "AM-PRM200", 495.0,
         "Hard aged cheese wedge ideal for grating over pasta and salads.",
         "parmesan cheese dairy pasta amul"),
        ("GRO-019", "Unsweetened Almond Drink 1L", "Snacks & Drinks", "Dabur", "DB-ALM1L", 249.0,
         "Plant-based almond beverage for coffee, oats, and smoothies.",
         "almond milk vegan beverage"),
        ("GRO-020", "Fresh Baby Spinach 250g", "Fresh Vegetables", "Mother Dairy", "VG-SPN250", 45.0,
         "Washed tender spinach leaves for curries, salads, and smoothies.",
         "spinach fresh vegetables greens salad"),
        ("GRO-021", "Whole-Grain Rolled Oats 1kg", "Atta, Rice & Dal", "Britannia", "BR-OAT1K", 199.0,
         "Hearty rolled oats for morning porridge and overnight oats.",
         "oats oatmeal breakfast fiber"),
        ("GRO-022", "Aged Cheddar Cheese Block 200g", "Dairy, Bread & Eggs", "Amul", "AM-CHD200", 240.0,
         "Rich cheddar cheese block for sandwiches and toasties.",
         "cheddar cheese dairy sandwich amul"),
        ("GRO-023", "Sparkling Lemon Lime Drink (6-Pack)", "Snacks & Drinks", "Haldiram's", "HD-SPK6", 240.0,
         "Refreshing zero-sugar citrus sparkling beverage pack.",
         "sparkling water citrus drink"),
        ("GRO-024", "Pure Amber Maple Syrup 250ml", "Snacks & Drinks", "Dabur", "DB-MPL250", 549.0,
         "Natural maple syrup for pancakes, waffles, and oats.",
         "maple syrup breakfast sweet"),
        ("GRO-025", "Fresh Desi Tomatoes 1kg", "Fresh Vegetables", "Mother Dairy", "VG-TOM1K", 48.0,
         "Farm-picked ripe red tomatoes for daily Indian cooking.",
         "tomatoes fresh vegetables cooking curry"),
        ("GRO-026", "Shimla Crisp Red Apples 1kg", "Fresh Fruits", "Mother Dairy", "FR-APL1K", 180.0,
         "Sweet and crunchy fresh red apples packed per kilogram.",
         "apples fresh fruits snack"),
        ("GRO-027", "Whole Wheat Chakki Atta 5kg", "Atta, Rice & Dal", "Aashirvaad", "AA-ATT5K", 265.0,
         "100% whole wheat chakki-ground atta for soft rotis and parathas.",
         "atta wheat flour roti aashirvaad"),
        ("GRO-028", "Unpolished Turmeric & Garam Masala Pack", "Masalas", "Tata Sampann", "TS-MAS200", 145.0,
         "Aromatic spice duo crafted with natural essential oils intact.",
         "masalas turmeric spices tata sampann"),
        ("GRO-029", "Pure Cow Ghee 500ml Jar", "Oils & Ghee", "Amul", "AM-GHE500", 345.0,
         "Granular aromatic cow ghee for tadka, rotis, and festive sweets.",
         "ghee oils clarified butter amul"),
        ("GRO-030", "Aloo Bhujia & Khatta Meetha Combo", "Snacks & Drinks", "Haldiram's", "HD-BHU400", 130.0,
         "Classic crispy Indian namkeen snacks for tea-time.",
         "namkeen bhujia snacks haldirams"),
        ("GRO-031", "Whole Wheat Marie & Digestive Pack", "Snacks & Drinks", "Britannia", "BR-MAR400", 90.0,
         "Light tea-time biscuits made with whole wheat.",
         "biscuits tea snacks britannia"),
        ("GRO-032", "Pure Forest Honey 500g", "Snacks & Drinks", "Dabur", "DB-HNY500", 235.0,
         "Natural honey rich in antioxidants for morning warm water or toast.",
         "honey dabur natural breakfast"),
    ]

    # Electronics (12 items) — Subcategories: Mobiles, Laptops, Earphones, Smartwatches, Speakers, Accessories
    electronics_items = [
        ("ELE-001", "Airdopes ANC True Wireless Earbuds", "Earphones", "boAt", "BT-ANC141", 1999.0,
         "Bluetooth true wireless earbuds with active noise cancellation and charging case.",
         "earphones earbuds wireless bluetooth audio boat"),
        ("ELE-002", "Mechanical Compact Wireless Keyboard", "Accessories", "Samsung", "SM-KB75", 3999.0,
         "Compact multi-device wireless keyboard built for fast typing and coding.",
         "keyboard wireless peripherals desk laptop"),
        ("ELE-003", "Silent Ergonomic Wireless Mouse", "Accessories", "Noise", "NS-MS200", 1199.0,
         "Ergonomic optical wireless mouse with quiet clicks and adjustable DPI.",
         "mouse wireless peripherals laptop"),
        ("ELE-004", "65W GaN Dual USB-C Fast Charger", "Accessories", "OnePlus", "OP-GAN65", 1999.0,
         "Compact GaN fast charger compatible with laptops, tablets, and phones.",
         "charger usb-c fast power oneplus"),
        ("ELE-005", "27-Inch Full HD IPS Monitor", "Accessories", "Samsung", "SM-MON27", 13999.0,
         "Slim-bezel IPS desktop monitor suited for coding, study, and media.",
         "monitor display screen samsung desk"),
        ("ELE-006", "20000mAh Fast Charging Power Bank", "Accessories", "boAt", "BT-PB20K", 1699.0,
         "Dual-output portable power bank for travel and daily backup.",
         "power bank battery charger boat"),
        ("ELE-007", "Flip Portable Waterproof Speaker", "Speakers", "JBL", "JBL-FLP6", 4999.0,
         "Compact portable Bluetooth speaker delivering punchy stereo sound.",
         "speakers bluetooth portable audio jbl"),
        ("ELE-008", "7-in-1 Aluminum USB-C Multiport Hub", "Accessories", "Apple", "AP-HUB7", 2499.0,
         "USB-C adapter with HDMI, SD slot, and high-speed USB ports.",
         "usb-c hub adapter laptop accessories"),
        ("ELE-009", "Galaxy 5G AMOLED Smartphone 128GB", "Mobiles", "Samsung", "SM-5G128", 24999.0,
         "5G smartphone featuring an AMOLED display and multi-lens camera.",
         "mobiles smartphone 5g android samsung"),
        ("ELE-010", "Thin & Light 14-inch Laptop 16GB/512GB", "Laptops", "Apple", "AP-BOOK14", 69990.0,
         "Lightweight aluminum laptop with long battery life for work and study.",
         "laptops notebook computer apple"),
        ("ELE-011", "WH Wireless Noise-Cancelling Headphones", "Earphones", "Sony", "SN-WH720", 7999.0,
         "Over-ear wireless headphones with balanced sound and ambient mode.",
         "earphones headphones wireless anc sony"),
        ("ELE-012", "ColorFit AMOLED Calling Smartwatch", "Smartwatches", "Noise", "NS-CFPRO", 2799.0,
         "AMOLED smartwatch with Bluetooth calling and fitness activity tracking.",
         "smartwatches fitness wearable watch noise"),
    ]

    # Fashion (12 items) — Subcategories: Men's Fashion, Women's Fashion, Casual Wear, Ethnic Wear, Sportswear
    fashion_items = [
        ("FAS-001", "Men's Oxford Button-Down Shirt", "Men's Fashion", "Allen Solly", "AS-OXF01", 1499.0,
         "100% cotton tailored shirt suitable for office and smart-casual wear.",
         "mens fashion shirt cotton allen solly"),
        ("FAS-002", "Heavyweight Fleece Pullover Hoodie", "Casual Wear", "Roadster", "RD-HOD02", 1699.0,
         "Soft brushed cotton-blend hoodie for everyday campus and street style.",
         "casual wear hoodie sweatshirt roadster"),
        ("FAS-003", "Men's Slim Tapered Stretch Chinos", "Men's Fashion", "Levi's", "LV-CHN03", 1999.0,
         "Stretch cotton chino trousers designed for all-day comfort.",
         "mens fashion chinos trousers levis"),
        ("FAS-004", "Lightweight Utility Bomber Jacket", "Casual Wear", "Roadster", "RD-JKT04", 2499.0,
         "Wind-resistant everyday bomber jacket with utility sleeve pocket.",
         "casual wear jacket outerwear roadster"),
        ("FAS-005", "Classic Cotton Crewneck Tee (Pack of 2)", "Casual Wear", "Puma", "PM-TEE2", 1199.0,
         "Breathable pure cotton crewneck t-shirts for daily casual wear.",
         "casual wear t-shirt puma"),
        ("FAS-006", "Men's Festive Cotton Kurta", "Ethnic Wear", "Allen Solly", "AS-KRT06", 1599.0,
         "Breathable straight-fit cotton kurta suited for festive occasions.",
         "ethnic wear kurta mens fashion"),
        ("FAS-007", "Women's Ribbed Knit Cardigan", "Women's Fashion", "W", "W-CRD07", 1899.0,
         "Soft knit layer crafted for effortless everyday styling.",
         "womens fashion sweater cardigan"),
        ("FAS-008", "511 Slim Fit Indigo Denim Jeans", "Men's Fashion", "Levi's", "LV-511", 2599.0,
         "Classic five-pocket stretch denim jeans in deep indigo wash.",
         "mens fashion jeans denim levis"),
        ("FAS-009", "Women's Embroidered Festive Kurta Set", "Ethnic Wear", "Biba", "BB-KRT09", 2399.0,
         "Printed cotton-blend kurta paired with matching palazzos.",
         "ethnic wear womens fashion kurti biba"),
        ("FAS-010", "Training Full-Zip Track Jacket", "Sportswear", "Adidas", "AD-TRK10", 2999.0,
         "Moisture-wicking athletic track jacket for warmups and workouts.",
         "sportswear jacket running training adidas"),
        ("FAS-011", "Women's Cotton Casual Top", "Women's Fashion", "W", "W-TOP11", 1199.0,
         "Relaxed breathable tunic top for work and weekend outings.",
         "womens fashion top casual"),
        ("FAS-012", "Essential Training Polo T-Shirt", "Sportswear", "Puma", "PM-POL12", 1299.0,
         "Quick-dry athletic polo shirt built for active days.",
         "sportswear polo tshirt puma"),
    ]

    # Footwear (10 items) — Subcategories: Shoes, Sandals, Slippers, Sports Shoes
    footwear_items = [
        ("FTW-001", "Revolution Cloud Running Shoes", "Sports Shoes", "Nike", "NK-REV7", 3695.0,
         "Cushioned lightweight running shoes designed for road runs and gym sessions.",
         "sports shoes running sneakers nike"),
        ("FTW-002", "Classic White Court Sneakers", "Shoes", "Adidas", "AD-CRT2", 3299.0,
         "Clean low-top white sneakers pairing effortlessly with jeans or chinos.",
         "shoes sneakers casual white adidas"),
        ("FTW-003", "Outdoor Grip Trekking Shoes", "Shoes", "Campus", "CP-TRK3", 2199.0,
         "Rugged high-traction outdoor shoes for trails and monsoon walks.",
         "shoes outdoor hiking boots campus"),
        ("FTW-004", "FlexFoam Everyday Walking Shoes", "Sports Shoes", "Skechers", "SK-FLX4", 3499.0,
         "Breathable mesh walking and gym trainers with cushioned insoles.",
         "sports shoes walking gym skechers"),
        ("FTW-005", "Soft Cushion Recovery Slippers", "Slippers", "Relaxo", "RX-SLP5", 499.0,
         "Lightweight contoured daily slippers for home and casual use.",
         "slippers slides sandals relaxo"),
        ("FTW-006", "Leather Casual Ankle Boots", "Shoes", "Bata", "BT-BOT6", 2499.0,
         "Pull-on ankle boots with durable TPR outsole.",
         "shoes boots formal casual bata"),
        ("FTW-007", "Performance Running Ankle Socks (3-Pack)", "Sports Shoes", "Nike", "NK-SCK3", 599.0,
         "Sweat-wicking cushioned ankle socks for sports and sneakers.",
         "sports shoes socks nike"),
        ("FTW-008", "Mesh Slip-On Walking Sneakers", "Shoes", "Campus", "CP-SLP8", 1399.0,
         "Easy slip-on knit sneakers for daily commuting.",
         "shoes sneakers campus slip on"),
        ("FTW-009", "Adjustable Strap Outdoor Sandals", "Sandals", "Bata", "BT-SND9", 999.0,
         "Durable velcro-strap everyday sandals with cushioned footbed.",
         "sandals footwear everyday bata"),
        ("FTW-010", "Formal Oxford Derby Shoes", "Shoes", "Bata", "BT-FRM10", 1999.0,
         "Classic black lace-up formal shoes for office and events.",
         "shoes formal leather bata"),
    ]

    # Home & Kitchen (10 items) — Subcategories: Kitchen Appliances, Cookware, Home Essentials, Cleaning Products
    home_items = [
        ("HOM-001", "Electric Stainless Steel Kettle 1.5L", "Kitchen Appliances", "Prestige", "PR-KTL15", 999.0,
         "Auto shut-off stainless electric kettle for boiling water, tea, and coffee.",
         "kitchen appliances kettle prestige"),
        ("HOM-002", "Non-Stick Ceramic Frying Pan 26cm", "Cookware", "Pigeon", "PG-PAN26", 899.0,
         "Scratch-resistant non-stick frying pan with cool-touch handle.",
         "cookware frying pan kitchen pigeon"),
        ("HOM-003", "Borosilicate Glass Storage Set (6-Pc)", "Home Essentials", "Milton", "ML-GLS6", 1199.0,
         "Airtight microwave-safe glass lunch and meal-prep containers.",
         "home essentials storage containers milton"),
        ("HOM-004", "Air Fryer & Aroma Diffuser Home Set", "Kitchen Appliances", "Philips", "PH-AIR04", 5499.0,
         "Compact rapid-air kitchen appliance for low-oil crisp cooking.",
         "kitchen appliances philips fryer"),
        ("HOM-005", "Combed Cotton Bath Towel Set (2-Pc)", "Home Essentials", "Milton", "ML-TWL2", 799.0,
         "Soft quick-dry cotton bath towels for daily use.",
         "home essentials towels bath"),
        ("HOM-006", "Stainless Steel Kitchen Knife Set (3-Pc)", "Cookware", "Pigeon", "PG-KNF3", 649.0,
         "Sharp stainless chef, utility, and paring knife set.",
         "cookware knives kitchen pigeon"),
        ("HOM-007", "LED Eye-Care Study Desk Lamp", "Home Essentials", "Philips", "PH-LMP7", 1299.0,
         "Adjustable flicker-free LED study lamp with touch dimming.",
         "home essentials desk lamp lighting philips"),
        ("HOM-008", "Thermosteel Vacuum Flask 1L", "Home Essentials", "Milton", "ML-FLK1L", 899.0,
         "Double-wall stainless flask keeping beverages hot or cold for hours.",
         "home essentials bottle flask milton"),
        ("HOM-009", "Svachh Stainless Pressure Cooker 3L", "Cookware", "Prestige", "PR-CKR3L", 1899.0,
         "Induction-compatible stainless steel pressure cooker with safety lid.",
         "cookware pressure cooker prestige"),
        ("HOM-010", "Herbal Surface & Dish Cleaning Liquid 1L", "Cleaning Products", "Dabur", "DB-CLN1L", 249.0,
         "Plant-based grease-cutting dish and kitchen surface cleaner.",
         "cleaning products dishwash kitchen"),
    ]

    # Accessories (12 items) — Subcategories: Watches, Bags, Wallets, Jewellery
    accessories_items = [
        ("ACC-001", "Neo Classic Stainless Analog Watch", "Watches", "Titan", "TT-NEO01", 3495.0,
         "Minimalist quartz wristwatch with stainless steel strap and date window.",
         "watches analog wristwatch titan"),
        ("ACC-002", "boAt Wave Call Bluetooth Smartwatch", "Watches", "boAt", "BT-WAV02", 1999.0,
         "Lightweight smartwatch with fitness modes and call alerts.",
         "watches smartwatch boat"),
        ("ACC-003", "Laptop Backpack 28L Rain-Cover Edition", "Bags", "Wildcraft", "WC-BP28", 1599.0,
         "Padded laptop backpack built for college, office, and daily travel.",
         "bags backpack laptop wildcraft"),
        ("ACC-004", "UV400 Polarized Wayfarer Sunglasses", "Jewellery", "Fastrack", "FT-SUN04", 999.0,
         "Matte lightweight polarized sunglasses for sunny commutes.",
         "sunglasses eyewear fastrack"),
        ("ACC-005", "Classic Leather Bifold Men's Wallet", "Wallets", "Titan", "TT-WLT05", 899.0,
         "Slim full-grain leather wallet with card slots and currency divider.",
         "wallets leather wallet titan"),
        ("ACC-006", "Quick-Release Nylon Watch Strap", "Watches", "Fastrack", "FT-STP06", 499.0,
         "Breathable woven replacement strap for 20mm watches.",
         "watches strap fastrack"),
        ("ACC-007", "Insulated Everyday Sipper Bottle 750ml", "Bags", "Skybags", "SB-BTL07", 549.0,
         "Leak-proof everyday bottle built for backpacks and gym bags.",
         "bags bottle skybags"),
        ("ACC-008", "Padded 15.6-inch Laptop Sleeve", "Bags", "Safari", "SF-SLV08", 699.0,
         "Protective zippered laptop sleeve with accessory pocket.",
         "bags laptop sleeve safari"),
        ("ACC-009", "Cabin Hard-Shell Trolley Suitcase 55cm", "Bags", "American Tourister", "AT-TRL55", 3999.0,
         "360-degree spinner cabin luggage with TSA combination lock.",
         "bags luggage suitcase american tourister"),
        ("ACC-010", "Minimalist Gold-Plated Pendant Necklace", "Jewellery", "Titan", "TT-JWL10", 1299.0,
         "Delicate everyday pendant chain with anti-tarnish finish.",
         "jewellery necklace pendant"),
        ("ACC-011", "Vintage Digital & Analog Resin Watch", "Watches", "Casio", "CS-VNT11", 2195.0,
         "Iconic retro water-resistant everyday wristwatch.",
         "watches casio analog"),
        ("ACC-012", "Printed Casual Daypack 22L", "Bags", "Skybags", "SB-DAY22", 1099.0,
         "Lightweight water-resistant college and casual travel daypack.",
         "bags backpack skybags"),
    ]

    # Beauty & Wellness (6 items) — Subcategories: Skincare, Hair Care, Makeup, Bath & Body
    beauty_items = [
        ("BEA-001", "Soft Light Moisturizing Cream 200ml", "Skincare", "Nivea", "NV-CRM200", 299.0,
         "Non-greasy vitamin E & jojoba oil daily face and body moisturizer.",
         "skincare moisturizer cream nivea"),
        ("BEA-002", "Onion & Biotin Hair Fall Control Shampoo", "Hair Care", "Mamaearth", "ME-SHM250", 349.0,
         "Sulfate-free nourishing shampoo for gentle daily scalp cleansing.",
         "hair care shampoo mamaearth"),
        ("BEA-003", "Niacinamide 10% Clarifying Face Serum", "Skincare", "Minimalist", "MN-NIA30", 599.0,
         "Fragrance-free daily serum formulated for balanced skin tone.",
         "skincare serum minimalist"),
        ("BEA-004", "9-to-5 Matte Lip Colour", "Makeup", "Lakmé", "LK-MAT04", 499.0,
         "Long-wear smooth matte lipstick enriched with primer.",
         "makeup lipstick lakme"),
        ("BEA-005", "Deeply Nourishing Body Wash 250ml", "Bath & Body", "Dove", "DV-BW250", 225.0,
         "Gentle sulfate-free creamy body wash for soft hydrated skin.",
         "bath body wash soap dove"),
        ("BEA-006", "Ubtan Gentle Face Wash 100ml", "Skincare", "Mamaearth", "ME-FW100", 259.0,
         "Turmeric and saffron daily face cleanser.",
         "skincare face wash mamaearth"),
    ]

    # Additional Categories: Toys & Stationery, Pet Supplies, Sports & Fitness, Puja Store
    toys_items = [
        ("TOY-001", "Wooden Building Blocks Learning Set", "Toys & Stationery", "ToyCraft", "TC-BLK01", 599.0,
         "Smooth painted wooden building blocks for creative play.",
         "toys wooden blocks kids"),
        ("TOY-002", "A5 Ruled Spiral Notebook & Gel Pen Set", "Toys & Stationery", "PaperNote", "PN-NTB02", 249.0,
         "Thick 100-GSM ruled study notebook paired with smooth gel pens.",
         "stationery notebook pen study"),
    ]
    pet_items = [
        ("PET-001", "Adult Dog Dry Kibble Nutrition 3kg", "Pet Supplies", "PawPure", "PP-DOG3K", 699.0,
         "Balanced dry dog food kibble with protein and vitamins.",
         "pet supplies dog food"),
        ("PET-002", "Sisal Rope Cat Scratching Post Toy", "Pet Supplies", "PawPure", "PP-CAT02", 549.0,
         "Compact scratching post and dangling ball toy for indoor cats.",
         "pet supplies cat toy"),
    ]
    sports_items = [
        ("SPT-001", "6mm Anti-Slip TPE Yoga & Exercise Mat", "Sports & Fitness", "Nivia", "NV-YOG06", 799.0,
         "Cushioned anti-slip yoga mat with carry strap for home workouts.",
         "sports fitness yoga mat exercise"),
        ("SPT-002", "Kashmir Willow Cricket Bat & Leather Ball", "Sports & Fitness", "SG", "SG-CRK02", 1499.0,
         "Full-size willow cricket bat bundled with practice leather ball.",
         "sports fitness cricket bat ball"),
    ]
    puja_items = [
        ("PUJ-001", "Handcrafted Brass Akhand Diya Lamp", "Puja Store", "ShubhKraft", "SK-DYA01", 399.0,
         "Traditional solid brass oil diya lamp for daily puja and festivals.",
         "puja store brass diya lamp"),
        ("PUJ-002", "Sandalwood & Jasmine Agarbatti Pack", "Puja Store", "ShubhKraft", "SK-INC02", 149.0,
         "Low-smoke natural fragrance incense sticks with ceramic holder.",
         "puja store agarbatti incense"),
    ]

    catalog: list[dict[str, Any]] = []
    for items, cat, is_syn, src in [
        (grocery_items, "Grocery", 1, grocery_source),
        (electronics_items, "Electronics", 1, ext_source),
        (fashion_items, "Fashion", 1, ext_source),
        (footwear_items, "Footwear", 1, ext_source),
        (home_items, "Home & Kitchen", 1, ext_source),
        (accessories_items, "Accessories", 1, ext_source),
        (beauty_items, "Beauty & Wellness", 1, ext_source),
        (toys_items, "Toys & Stationery", 1, ext_source),
        (pet_items, "Pet Supplies", 1, ext_source),
        (sports_items, "Sports & Fitness", 1, ext_source),
        (puja_items, "Puja Store", 1, ext_source),
    ]:
        for sku, name, subcat, brand, model, price, desc, feats in items:
            catalog.append(
                {
                    "sku": sku,
                    "name": name,
                    "category": cat,
                    "subcategory": subcat,
                    "brand": brand,
                    "model": model,
                    "price": price,
                    "original_price": None,
                    "discount_pct": None,
                    "description": desc,
                    "features": feats,
                    "image_url": resolve_product_image(sku, cat),
                    "product_url": "",
                    "availability": "Sample Demo Item",
                    "is_synthetic": is_syn,
                    "data_source": src,
                    "stock": None,
                    "rating": None,
                    "review_count": None,
                }
            )
    return catalog


def clean_products_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate the raw product DataFrame using Pandas without fabricating missing metrics."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["sku"]).reset_index(drop=True)
    cleaned["name"] = cleaned["name"].fillna("Unnamed Product").astype(str).str.strip()
    cleaned["category"] = cleaned["category"].fillna("Grocery").astype(str).str.strip()
    cleaned["subcategory"] = cleaned["subcategory"].fillna(cleaned["category"]).astype(str).str.strip()
    cleaned["brand"] = cleaned["brand"].fillna("Generic").astype(str).str.strip()
    if "model" in cleaned.columns:
        cleaned["model"] = cleaned["model"].fillna("").astype(str).str.strip()
    cleaned["description"] = cleaned["description"].fillna("").astype(str).str.strip()
    cleaned["features"] = cleaned["features"].fillna("").astype(str).str.strip()
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce").fillna(99.0).clip(lower=1.0)
    if "rating" in cleaned.columns:
        cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce").clip(1.0, 5.0)
    if "stock" in cleaned.columns:
        cleaned["stock"] = pd.to_numeric(cleaned["stock"], errors="coerce")
    return cleaned


def _seed_demo_users(db_path: Path | str) -> dict[str, int]:
    """Create the 4 family persona accounts, 1 cold-start account, 1 admin, and 18 synthetic users."""
    demo_accounts = [
        # (name, email, password, role, age, gender, occupation, categories, tags)
        ("Maya (Mother)", "mother@intellishop.demo", "DemoPass123!", "customer",
         44, "Female", "Homemaker & Architect",
         ["Grocery", "Home & Kitchen"],
         ["Organic Grocery", "Breakfast", "Cookware", "Kitchen"]),
        ("Raj (Father)", "father@intellishop.demo", "DemoPass123!", "customer",
         46, "Male", "Senior Systems Manager",
         ["Electronics", "Accessories"],
         ["Audio", "Peripherals", "Power", "Watches"]),
        ("Aarav (Engineering Student)", "student@intellishop.demo", "DemoPass123!", "customer",
         21, "Male", "B.Tech Engineering Student",
         ["Accessories", "Fashion", "Footwear"],
         ["Watches", "Hoodies", "Sneakers", "Laptop Bags"]),
        ("Riya (Younger Student)", "younger@intellishop.demo", "DemoPass123!", "customer",
         16, "Female", "High School Student",
         ["Electronics", "Footwear"],
         ["Earbuds", "Sneakers", "Portable Audio", "Casual Shoes"]),
        ("Kiran (Cold-Start User)", "newuser@intellishop.demo", "DemoPass123!", "customer",
         28, "Prefer not to say", "Product Analyst",
         ["Grocery", "Electronics"],
         ["Coffee", "Breakfast", "Wireless Audio"]),
        ("IntelliShop Admin", "admin@intellishop.demo", "AdminPass123!", "admin",
         30, "Prefer not to say", "Platform Administrator",
         ["Grocery", "Electronics", "Fashion", "Footwear", "Home & Kitchen", "Accessories"],
         ["All Categories"]),
    ]

    # Add 18 synthetic community users so Collaborative Filtering has strong patterns
    community_profiles = [
        (["Grocery", "Home & Kitchen"], "Home Chef"),
        (["Grocery"], "Daily Shopper"),
        (["Grocery", "Fashion"], "Working Parent"),
        (["Electronics", "Accessories"], "Software Engineer"),
        (["Electronics", "Home & Kitchen"], "Remote Worker"),
        (["Fashion", "Footwear", "Accessories"], "College Student"),
        (["Footwear", "Electronics"], "Fitness Enthusiast"),
        (["Grocery", "Home & Kitchen"], "Nutrition Coach"),
        (["Electronics", "Footwear"], "Gamer & Runner"),
    ]
    for idx in range(1, 19):
        cats, occ = community_profiles[(idx - 1) % len(community_profiles)]
        demo_accounts.append(
            (
                f"Shopper {idx:02d}",
                f"shopper{idx:02d}@synthetic.demo",
                "Synthetic123!",
                "customer",
                20 + (idx % 25),
                "Prefer not to say",
                occ,
                cats,
                cats,
            )
        )

    email_to_id: dict[str, int] = {}
    for name, email, pw, role, age, gender, occ, cats, tags in demo_accounts:
        existing = get_user_by_email(email, db_path=db_path)
        if existing is None:
            user = create_user(name, email, pw, role=role, db_path=db_path)
            save_user_onboarding(
                user["id"], name, age, gender, occ, cats, tags, db_path=db_path
            )
            email_to_id[email] = int(user["id"])
        else:
            email_to_id[email] = int(existing["id"])
    return email_to_id


def _generate_synthetic_interactions(
    products_df: pd.DataFrame,
    email_to_id: dict[str, int],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic chronological interactions & multi-item purchase baskets.

    Why structured baskets?
    - Enables association rule mining (e.g., Bread -> Butter + Jam; Pasta -> Marinara + Parmesan).
    - Keeps Kiran (newuser@intellishop.demo) at 0 interactions to prove cold-start handling.
    """
    rng = random.Random(seed)
    sku_to_id = dict(zip(products_df["sku"], products_df["id"]))
    base_time = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    records: list[dict[str, Any]] = []
    order_counter = 100

    # Reusable co-purchase baskets (strong grocery patterns + extension bundles)
    grocery_baskets = [
        ["GRO-001", "GRO-002", "GRO-003"],            # Bread + Butter + Jam
        ["GRO-001", "GRO-002", "GRO-005"],            # Bread + Butter + Eggs
        ["GRO-006", "GRO-004", "GRO-012"],            # Coffee + Milk + Granola
        ["GRO-016", "GRO-017", "GRO-018"],            # Spaghetti + Marinara + Parmesan
        ["GRO-010", "GRO-011", "GRO-012"],            # Greek Yogurt + Bananas + Granola
        ["GRO-005", "GRO-007", "GRO-020"],            # Eggs + Avocados + Spinach
        ["GRO-019", "GRO-021", "GRO-011"],            # Almond Milk + Rolled Oats + Bananas
        ["GRO-001", "GRO-013", "GRO-011"],            # Bread + Peanut Butter + Bananas
        ["GRO-008", "GRO-009", "GRO-020"],            # Basmati Rice + Olive Oil + Spinach
        ["GRO-014", "GRO-015", "GRO-024"],            # Green Tea + Dark Chocolate + Maple Syrup
        ["GRO-027", "GRO-028", "GRO-029"],            # Atta + Masalas + Ghee
        ["GRO-025", "GRO-026", "GRO-030"],            # Tomatoes + Apples + Haldiram Snacks
    ]
    electronics_baskets = [
        ["ELE-002", "ELE-003", "ELE-008"],            # Keyboard + Mouse + USB-C Hub
        ["ELE-001", "ELE-004", "ELE-006"],            # Earbuds + Charger + Power Bank
        ["ELE-005", "ELE-002", "ELE-003"],            # Monitor + Keyboard + Mouse
        ["ELE-007", "ELE-006", "ELE-004"],            # Speaker + Power Bank + Charger
        ["ELE-009", "ELE-001", "ELE-012"],            # Smartphone + Earbuds + Smartwatch
    ]
    student_fashion_baskets = [
        ["ACC-001", "FAS-001", "FTW-002"],            # Analog Watch + Oxford Shirt + White Sneakers
        ["ACC-002", "FTW-001", "FTW-007"],            # Smart Watch + Running Shoes + Socks
        ["FAS-002", "FAS-008", "FTW-002"],            # Hoodie + Jeans + White Sneakers
        ["ACC-003", "ACC-008", "ACC-007"],            # Laptop Backpack + Sleeve + Bottle
        ["FAS-004", "FTW-006", "ACC-005"],            # Bomber Jacket + Boots + Wallet
        ["BEA-001", "BEA-003", "BEA-005"],            # Moisturizer + Serum + Body Wash
    ]
    home_baskets = [
        ["HOM-001", "GRO-006", "HOM-008"],            # Kettle + Coffee + Flask
        ["HOM-002", "HOM-006", "GRO-009"],            # Frying Pan + Knife Set + Olive Oil
        ["HOM-003", "HOM-005", "HOM-004"],            # Glass Storage + Towels + Air Fryer
        ["HOM-009", "GRO-008", "GRO-029"],            # Pressure Cooker + Basmati Rice + Ghee
    ]

    def add_basket(user_id: int, skus: list[str], day_offset: int, hour: int) -> None:
        nonlocal order_counter
        order_counter += 1
        oid = f"SEED-{order_counter}"
        ts = base_time + timedelta(days=day_offset, hours=hour)
        for idx, sku in enumerate(skus):
            pid = int(sku_to_id[sku])
            # View then cart_add then purchase in chronological order
            records.append(
                {
                    "user_id": user_id,
                    "product_id": pid,
                    "interaction_type": "view",
                    "rating": None,
                    "weight": INTERACTION_WEIGHTS["view"],
                    "order_id": None,
                    "created_at": (ts + timedelta(minutes=idx * 2)).isoformat(timespec="seconds"),
                }
            )
            records.append(
                {
                    "user_id": user_id,
                    "product_id": pid,
                    "interaction_type": "cart_add",
                    "rating": None,
                    "weight": INTERACTION_WEIGHTS["cart_add"],
                    "order_id": None,
                    "created_at": (ts + timedelta(minutes=idx * 2 + 1)).isoformat(timespec="seconds"),
                }
            )
            records.append(
                {
                    "user_id": user_id,
                    "product_id": pid,
                    "interaction_type": "purchase",
                    "rating": round(rng.uniform(4.2, 5.0), 1),
                    "weight": INTERACTION_WEIGHTS["purchase"],
                    "order_id": oid,
                    "created_at": (ts + timedelta(minutes=idx * 2 + 5)).isoformat(timespec="seconds"),
                }
            )

    # 1. Family personas (distinct, realistic patterns)
    mother_id = email_to_id["mother@intellishop.demo"]
    for d, basket in enumerate([grocery_baskets[0], grocery_baskets[3], home_baskets[0], grocery_baskets[5]]):
        add_basket(mother_id, basket, day_offset=d * 3, hour=10)

    father_id = email_to_id["father@intellishop.demo"]
    for d, basket in enumerate([electronics_baskets[0], electronics_baskets[1], electronics_baskets[2]]):
        add_basket(father_id, basket, day_offset=d * 4 + 1, hour=19)

    student_id = email_to_id["student@intellishop.demo"]
    for d, basket in enumerate([student_fashion_baskets[0], student_fashion_baskets[2], student_fashion_baskets[3]]):
        add_basket(student_id, basket, day_offset=d * 3 + 2, hour=16)

    younger_id = email_to_id["younger@intellishop.demo"]
    for d, basket in enumerate([electronics_baskets[1], student_fashion_baskets[1], electronics_baskets[3]]):
        add_basket(younger_id, basket, day_offset=d * 4 + 2, hour=17)

    # Note: newuser@intellishop.demo intentionally gets ZERO interactions (cold-start demo!)

    # 2. Community shoppers (for strong Collaborative Filtering & Apriori support)
    for idx in range(1, 19):
        uid = email_to_id[f"shopper{idx:02d}@synthetic.demo"]
        cluster = (idx - 1) % 4
        if cluster == 0:  # Grocery + Home lovers
            chosen = rng.sample(grocery_baskets, 4) + rng.sample(home_baskets, 1)
        elif cluster == 1:  # Grocery regulars
            chosen = rng.sample(grocery_baskets, 5)
        elif cluster == 2:  # Tech + Accessories
            chosen = rng.sample(electronics_baskets, 3) + [student_fashion_baskets[3]]
        else:  # Fashion + Footwear + Younger Tech
            chosen = rng.sample(student_fashion_baskets, 3) + [electronics_baskets[1]]

        for step, basket in enumerate(chosen):
            add_basket(uid, basket, day_offset=step * 3 + (idx % 3), hour=(9 + idx) % 23)

        # Extra browse/like signals so TF-IDF & CF have rich non-purchase signals too
        all_pids = list(sku_to_id.values())
        for extra_step in range(4):
            pid = rng.choice(all_pids)
            itype = rng.choice(["view", "like"])
            ts = base_time + timedelta(days=20 + extra_step, hours=idx % 20)
            records.append(
                {
                    "user_id": uid,
                    "product_id": int(pid),
                    "interaction_type": itype,
                    "rating": 5.0 if itype == "like" else None,
                    "weight": INTERACTION_WEIGHTS[itype],
                    "order_id": None,
                    "created_at": ts.isoformat(timespec="seconds"),
                }
            )

    df = pd.DataFrame(records)
    df = df.drop_duplicates(
        subset=["user_id", "product_id", "interaction_type", "created_at"]
    ).sort_values("created_at").reset_index(drop=True)
    return df


def prepare_and_seed_database(
    db_path: Path | str | None = None,
    force_reseed: bool = False,
) -> dict[str, int]:
    """
    Ensure SQLite DB exists and is populated with cleaned products & seed interactions.
    Safe to call on every app startup: if products already exist and force_reseed is False,
    it exits immediately without overwriting live user data.
    """
    from database.db import DEFAULT_DB_PATH

    target_db = Path(db_path) if db_path else DEFAULT_DB_PATH
    init_db(target_db)

    with get_connection(target_db) as conn:
        existing_products = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        existing_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    if existing_products > 0 and existing_users > 0 and not force_reseed:
        return {"products": int(existing_products), "seeded": 0}

    raw_df = pd.DataFrame(_raw_product_catalog())
    cleaned_products = clean_products_dataframe(raw_df)
    PRODUCTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    cleaned_products.to_csv(PRODUCTS_CSV, index=False)

    upsert_products_df(cleaned_products, db_path=target_db)
    with get_connection(target_db) as conn:
        db_products_df = pd.read_sql_query("SELECT * FROM products ORDER BY id ASC", conn)

    email_to_id = _seed_demo_users(target_db)

    with get_connection(target_db) as conn:
        existing_interactions = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]

    if existing_interactions == 0 or force_reseed:
        interactions_df = _generate_synthetic_interactions(db_products_df, email_to_id)
        interactions_df.to_csv(INTERACTIONS_CSV, index=False)
        with get_connection(target_db) as conn:
            if force_reseed:
                conn.execute("DELETE FROM interactions")
            interactions_df.to_sql("interactions", conn, if_exists="append", index=False)

    set_engine_state("catalog_dirty", "1", db_path=target_db)
    set_engine_state("interactions_dirty", "1", db_path=target_db)
    return {"products": len(db_products_df), "seeded": 1}


if __name__ == "__main__":
    result = prepare_and_seed_database(force_reseed=True)
    print(f"Prepared and seeded IntelliShop database: {result}")
