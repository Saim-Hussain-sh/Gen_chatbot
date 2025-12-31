import json
import os
import ollama
from datetime import datetime
import uuid
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

DATASET_FILE = "Dataset.json"


# ===============================
# LOAD / SAVE DATA
# ===============================
def load_data():
    if not os.path.exists(DATASET_FILE):
        return {
            "config": {"admin_secret_key": "1234", "admin_phones": [], "restaurant_name": "RestoBot Fine Dining",
                       "max_admins": 2},
            "menu": {},
            "orders": {},
            "users": {},
            "logs": []
        }
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_data(data):
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


data_store = load_data()

# ===============================
# SESSION MEMORY
# ===============================
session_memory = {}  # key: user phone, value: list of messages


def add_to_memory(phone, message):
    session_memory.setdefault(phone, []).append(message)


def get_last_message(phone, n=1):
    msgs = session_memory.get(phone, [])
    if len(msgs) >= n:
        return msgs[-n]
    return None


def get_full_memory(phone):
    return session_memory.get(phone, [])


# ===============================
# SECURITY
# ===============================
# ===============================
# SECURITY
# ===============================
def admin_guard(user):
    if user.get("role") == "admin":
        return True
    # Log SECURITY_BLOCK
    phone = user.get("phone", "UNKNOWN")
    data_store.setdefault("logs", []).append({
        "event": "SECURITY_BLOCK",
        "phone": phone,
        "timestamp": datetime.now().isoformat()
    })
    save_data(data_store)
    # Print a console warning
    print(f"⚠️ SECURITY BLOCK triggered for phone: {phone}")
    return False


def staff_guard(user):
    return user.get("role") in ["admin", "staff"]


# ===============================
# HELP UI
# ===============================
def get_role_description(role):
    header = f"\n--- {role.upper()} DASHBOARD ---"
    if role == "admin":
        return (
            f"{header}\n"
            "• add item Cat | Name | Price\n"
            "• update price Name | Price\n"
            "• delete item Cat | Name\n"
            "• delete category Cat\n"
            "• rename item Cat | Old | New\n"
            "• show menu | view orders | help\n"
            "• view order <customer_phone>\n"
            "• update order <customer_phone> | <order_id> | <status>"
        )
    elif role == "staff":
        return (
            f"{header}\n"
            "• show menu\n"
            "• view orders\n"
            "• view order <customer_phone>\n"
            "• update order <customer_phone> | <order_id> | <status>\n"
            "• daily summary\n"
            "• help"
        )
    else:
        return (
            f"{header}\n"
            "• show menu\n"
            "• my orders\n"
            "• add item [quantity] <item_name>\n"
            "• place order\n"
            "• view last order\n"
            "• view all orders\n"
            "• help"
        )


# ===============================
# CASE-INSENSITIVE HELPERS
# ===============================
def find_category(cat_name):
    for cat in data_store["menu"]:
        if cat.lower() == cat_name.lower():
            return cat
    return None


def find_item(cat, item_name):
    for item in data_store["menu"][cat]:
        if item.lower() == item_name.lower():
            return item
    return None


# ===============================
# MENU & ORDERS
# ===============================
def show_menu_logic():
    res = f"📋 --- LIVE MENU ({datetime.now().strftime('%d-%b %I:%M %p')}) ---\n"
    for cat, items in data_store["menu"].items():
        res += f"\n[{cat.upper()}]\n"
        for item, price in items.items():
            res += f"• {item}: Rs {price}\n"
    return res


def view_cart(user):
    cart = data_store["orders"].get(user["phone"], {}).get("cart", [])
    if not cart:
        return "🛒 Your cart is empty."
    total = sum([item['price'] * item.get('quantity', 1) for item in cart])
    res = "🛒 CURRENT CART\n" + "=" * 40 + "\n"
    for item in cart:
        res += f"• {item['item']} x{item.get('quantity', 1)} — Rs {item['price'] * item.get('quantity', 1)}\n"
    res += f"\n💰 Total: Rs {total}\n"
    res += "=" * 40
    return res


def view_last_order(user):
    placed = data_store["orders"].get(user["phone"], {}).get("placed", [])
    if not placed:
        return "ℹ️ No previous orders found."
    last = placed[-1]
    res = "🧾 LAST PLACED ORDER\n" + "=" * 40 + "\n"
    res += f"Order ID: {last['order_id']}\n"
    for item in last["items"]:
        qty = item.get('quantity', 1)
        res += f"• {item['item']} x{qty} — Rs {item['price'] * qty}\n"
    res += f"\n💰 Total: Rs {last['total']}\n"
    res += f"⏰ Time: {last.get('timestamp', 'N/A')}\n"
    res += f"📌 Status: {last.get('status', 'Pending')}\n"
    res += "=" * 40
    return res


def view_all_orders(user):
    placed_orders = data_store["orders"].get(user["phone"], {}).get("placed", [])
    if not placed_orders:
        return "ℹ️ No orders found."
    res = "🧾 ALL PAST ORDERS\n" + "=" * 40 + "\n"
    for order in placed_orders:
        res += f"Order ID: {order['order_id']}\n"
        for item in order["items"]:
            qty = item.get('quantity', 1)
            res += f"• {item['item']} x{qty} — Rs {item['price'] * qty}\n"
        res += f"💰 Total: Rs {order['total']}\n"
        res += f"⏰ Time: {order.get('timestamp', 'N/A')}\n"
        res += f"📌 Status: {order.get('status', 'Pending')}\n"
        res += "-" * 40 + "\n"
    return res


# ===============================
# CUSTOMER COMMANDS (NEWLY ADDED/FIXED)
# ===============================
def handle_customer_commands(text, user):
    """Handle customer-specific commands for cart and order management"""
    t = text.strip().lower()

    # ===== SECURITY CHECK: Detect admin/staff command attempts =====
    ADMIN_STAFF_COMMANDS = ["update price", "delete item", "delete category", "rename item", "view orders",
                            "view order", "update order", "daily summary"]

    # Check if customer is trying admin/staff commands
    for admin_cmd in ADMIN_STAFF_COMMANDS:
        if t.startswith(admin_cmd):
            # Log SECURITY_BLOCK
            phone = user.get("phone", "UNKNOWN")
            attempt_details = {
                "event": "SECURITY_BLOCK",
                "phone": phone,
                "name": user.get("name", "UNKNOWN"),
                "role": user.get("role", "UNKNOWN"),
                "attempted_command": text,
                "timestamp": datetime.now().isoformat()
            }
            data_store.setdefault("logs", []).append(attempt_details)
            save_data(data_store)

            # Print console warning
            print(f"⚠️ SECURITY BLOCK triggered for phone: {phone} | Command: {text}")

            return f"❌ Access Denied! You do not have permission to use this command.\nThis attempt has been logged."

    # Special check for "add item" with pipe (admin format)
    if t.startswith("add item") and "|" in text:
        # This is admin format, block it
        phone = user.get("phone", "UNKNOWN")
        attempt_details = {
            "event": "SECURITY_BLOCK",
            "phone": phone,
            "name": user.get("name", "UNKNOWN"),
            "role": user.get("role", "UNKNOWN"),
            "attempted_command": text,
            "timestamp": datetime.now().isoformat()
        }
        data_store.setdefault("logs", []).append(attempt_details)
        save_data(data_store)

        # Print console warning
        print(f"⚠️ SECURITY BLOCK triggered for phone: {phone} | Command: {text}")

        return f"❌ Access Denied! You do not have permission to add items to the menu.\nThis attempt has been logged.\nTo add items to your cart, use: add item [quantity] <item_name>"

    # ===== Show menu =====
    if t == "show menu":
        return show_menu_logic()

    # ===== My orders (same as view all orders) =====
    if t == "my orders":
        return view_all_orders(user)

    # ===== View last order =====
    if t == "view last order":
        return view_last_order(user)

    # ===== View all orders =====
    if t == "view all orders":
        return view_all_orders(user)

    # ===== Add item to cart =====
    if t.startswith("add item"):
        try:
            # Parse: "add item [quantity] <item_name>" or "add item <item_name>"
            rest = text.split("add item", 1)[1].strip()

            # Try to extract quantity
            parts = rest.split()
            quantity = 1
            item_name = rest

            # Check if first part is a number
            if parts and parts[0].isdigit():
                quantity = int(parts[0])
                item_name = " ".join(parts[1:])

            # Search for item in menu (case-insensitive)
            found_item = None
            found_price = None
            found_cat = None

            for cat, items in data_store["menu"].items():
                for item, price in items.items():
                    if item.lower() == item_name.lower():
                        found_item = item
                        found_price = price
                        found_cat = cat
                        break
                if found_item:
                    break

            if not found_item:
                return f"❌ Item '{item_name}' not found in menu. Please check the menu and try again."

            # Initialize cart if doesn't exist
            phone = user["phone"]
            if phone not in data_store["orders"]:
                data_store["orders"][phone] = {"cart": [], "placed": []}
            if "cart" not in data_store["orders"][phone]:
                data_store["orders"][phone]["cart"] = []

            # Check if item already in cart
            cart = data_store["orders"][phone]["cart"]
            item_exists = False
            for cart_item in cart:
                if cart_item["item"].lower() == found_item.lower():
                    cart_item["quantity"] = cart_item.get("quantity", 1) + quantity
                    item_exists = True
                    break

            # Add new item if not exists
            if not item_exists:
                cart.append({
                    "item": found_item,
                    "price": found_price,
                    "quantity": quantity,
                    "category": found_cat
                })

            save_data(data_store)
            return f"✅ Added {quantity}x {found_item} to cart (Rs {found_price} each)\n\n{view_cart(user)}"

        except Exception as e:
            return f"❌ Invalid format. Use: add item [quantity] <item_name>\nExample: add item 2 Biryani"

    # ===== Place order =====
    if t == "place order":
        phone = user["phone"]
        cart = data_store["orders"].get(phone, {}).get("cart", [])

        if not cart:
            return "❌ Your cart is empty. Add items first using 'add item <item_name>'"

        # Calculate total
        total = sum([item['price'] * item.get('quantity', 1) for item in cart])

        # Generate order ID
        order_id = str(uuid.uuid4())[:8]

        # Create order
        order = {
            "order_id": order_id,
            "items": cart.copy(),
            "total": total,
            "timestamp": datetime.now().isoformat(),
            "status": "Pending"
        }

        # Move cart to placed orders
        if "placed" not in data_store["orders"][phone]:
            data_store["orders"][phone]["placed"] = []
        data_store["orders"][phone]["placed"].append(order)

        # Clear cart
        data_store["orders"][phone]["cart"] = []

        save_data(data_store)

        res = "✅ ORDER PLACED SUCCESSFULLY!\n" + "=" * 40 + "\n"
        res += f"Order ID: {order_id}\n"
        for item in order["items"]:
            qty = item.get('quantity', 1)
            res += f"• {item['item']} x{qty} — Rs {item['price'] * qty}\n"
        res += f"\n💰 Total: Rs {total}\n"
        res += f"⏰ Time: {order['timestamp']}\n"
        res += f"📌 Status: Pending\n"
        res += "=" * 40
        return res

    # ===== Help =====
    if t == "help":
        return get_role_description("customer")

    return None  # Return None if no customer command matched


# ===============================
# STAFF COMMANDS
# ===============================
def handle_staff_commands(text, user):
    if not staff_guard(user):
        return f"❌ You do not have staff access, {user['name']}."

    t = text.strip().lower()

    # ===== Show menu =====
    if "menu" in t:
        return show_menu_logic()

    # ===== View all orders =====
    if t.startswith("view orders"):
        res = ""
        for phone, orders in data_store.get("orders", {}).items():
            for order in orders.get("placed", []):
                res += f"\n📱 {phone} | Order ID: {order['order_id']} | Rs {order['total']} | {order.get('status', 'Pending')}"
        return res if res else "ℹ️ No orders found."

    # ===== View orders for a specific customer =====
    if t.startswith("view order"):
        try:
            _, phone = t.split("view order", 1)
            phone = phone.strip()
            orders_list = data_store.get("orders", {}).get(phone, {}).get("placed", [])
            if not orders_list:
                return f"ℹ️ No orders found for {phone}."
            res = f"📱 Orders for {phone}:\n"
            for order in orders_list:
                res += f"• Order ID: {order['order_id']} | Rs {order['total']} | {order.get('status', 'Pending')}\n"
            return res
        except:
            return "❌ Invalid format. Use: view order <customer_phone>"

    # ===== Update order status =====
    if t.startswith("update order"):
        try:
            _, rest = t.split("update order", 1)
            phone, order_id, status = [x.strip() for x in rest.split("|")]
            orders_list = data_store.get("orders", {}).get(phone, {}).get("placed", [])
            for order in orders_list:
                if order["order_id"] == order_id:
                    order["status"] = status
                    save_data(data_store)
                    return f"✅ Updated order {order_id} status to '{status}'."
            return f"❌ Order ID '{order_id}' not found for {phone}."
        except:
            return "❌ Invalid format. Use: update order <customer_phone> | <order_id> | <status>"

    # ===== Daily summary =====
    if t.startswith("daily summary"):
        total_orders = 0
        total_revenue = 0
        summary = ""
        for orders in data_store.get("orders", {}).values():
            for order in orders.get("placed", []):
                total_orders += 1
                total_revenue += order.get("total", 0)
        summary += f"📊 DAILY SUMMARY\nTotal Orders: {total_orders}\nTotal Revenue: Rs {total_revenue}\n"
        return summary if total_orders > 0 else "ℹ️ No orders placed today."

    # ===== Help =====
    if t == "help":
        return get_role_description("staff")

    return "❌ Command not recognized."


# ===============================
# ADMIN COMMANDS
# ===============================
def handle_admin_commands(text, user):
    if not admin_guard(user):
        return f"❌ You do not have admin access, {user['name']}."

    t = text.strip().lower()

    # ===== ADD ITEM =====
    if t.startswith("add item"):
        try:
            _, rest = text.split("add item", 1)
            cat, name, price = [x.strip() for x in rest.split("|")]
            data_store["menu"].setdefault(cat, {})[name] = int(price)
            save_data(data_store)
            return f"✅ Added {name} ({cat}) Rs {price}"
        except:
            return "❌ Invalid format. Use: add item Cat | Name | Price"

    # ===== UPDATE PRICE =====
    elif t.startswith("update price"):
        try:
            _, rest = text.split("update price", 1)
            name, price = [x.strip() for x in rest.split("|")]
            found = False
            for cat, items in data_store["menu"].items():
                for item in items:
                    if item.lower() == name.lower():
                        data_store["menu"][cat][item] = int(price)
                        save_data(data_store)
                        found = True
                        return f"✅ Updated price of {item} to Rs {price}"
            if not found:
                return f"❌ Item '{name}' not found in any category."
        except:
            return "❌ Invalid format. Use: update price Name | Price"

    # ===== DELETE ITEM =====
    elif t.startswith("delete item"):
        try:
            _, rest = text.split("delete item", 1)
            cat, name = [x.strip() for x in rest.split("|")]
            cat_found = find_category(cat)
            if not cat_found:
                return f"❌ Category '{cat}' not found."
            item_found = find_item(cat_found, name)
            if not item_found:
                return f"❌ Item '{name}' not found in category '{cat_found}'."
            del data_store["menu"][cat_found][item_found]
            if not data_store["menu"][cat_found]:
                del data_store["menu"][cat_found]  # remove empty category
            save_data(data_store)
            return f"✅ Deleted {item_found} from {cat_found}"
        except:
            return "❌ Invalid format. Use: delete item Cat | Name"

    # ===== DELETE CATEGORY =====
    elif t.startswith("delete category"):
        try:
            _, rest = text.split("delete category", 1)
            cat = rest.strip()
            cat_found = find_category(cat)
            if not cat_found:
                return f"❌ Category '{cat}' not found."
            del data_store["menu"][cat_found]
            save_data(data_store)
            return f"✅ Deleted category '{cat_found}'"
        except:
            return "❌ Invalid format. Use: delete category Cat"

    # ===== RENAME ITEM =====
    elif t.startswith("rename item"):
        try:
            _, rest = text.split("rename item", 1)
            cat, old_name, new_name = [x.strip() for x in rest.split("|")]
            cat_found = find_category(cat)
            if not cat_found:
                return f"❌ Category '{cat}' not found."
            item_found = find_item(cat_found, old_name)
            if not item_found:
                return f"❌ Item '{old_name}' not found in category '{cat_found}'."
            data_store["menu"][cat_found][new_name] = data_store["menu"][cat_found].pop(item_found)
            save_data(data_store)
            return f"✅ Renamed '{old_name}' to '{new_name}' in category '{cat_found}'"
        except:
            return "❌ Invalid format. Use: rename item Cat | Old | New"

    # ===== VIEW ORDERS / UPDATE ORDERS / SHOW MENU / HELP =====
    else:
        # Admin can perform staff commands as well
        return handle_staff_commands(text, user)


# ===============================
# ANALYTICS / SALES HELPERS
# ===============================
def get_most_sold_item():
    sales = {}
    for user_orders in data_store.get("orders", {}).values():
        for order in user_orders.get("placed", []):
            for item in order.get("items", []):
                name = item["item"]
                qty = item.get('quantity', 1)
                sales[name] = sales.get(name, 0) + qty

    if not sales:
        return None, 0
    return max(sales.items(), key=lambda x: x[1])


def get_least_sold_item():
    sales = {}
    for user_orders in data_store.get("orders", {}).values():
        for order in user_orders.get("placed", []):
            for item in order.get("items", []):
                name = item["item"]
                qty = item.get('quantity', 1)
                sales[name] = sales.get(name, 0) + qty

    if not sales:
        return None, 0
    return min(sales.items(), key=lambda x: x[1])


def get_average_selling_items():
    sales = {}
    for user_orders in data_store.get("orders", {}).values():
        for order in user_orders.get("placed", []):
            for item in order.get("items", []):
                name = item["item"]
                qty = item.get('quantity', 1)
                sales[name] = sales.get(name, 0) + qty

    if not sales:
        return [], 0

    avg_qty = sum(sales.values()) / len(sales)
    average_items = [name for name, qty in sales.items() if qty == int(avg_qty)]
    return average_items, int(avg_qty) if average_items else ([], 0)


def get_most_expensive_item():
    max_price = 0
    expensive_item = None
    for cat, items in data_store.get("menu", {}).items():
        for item, price in items.items():
            if price > max_price:
                max_price = price
                expensive_item = item
    return expensive_item, max_price


def get_cheapest_item():
    min_price = float('inf')
    cheap_item = None
    for cat, items in data_store.get("menu", {}).items():
        for item, price in items.items():
            if price < min_price:
                min_price = price
                cheap_item = item
    return cheap_item, min_price


# ===============================
# RAG / LLaMA
# ===============================
def initialize_rag():
    print(f"🔧 [{datetime.now().strftime('%H:%M:%S')}] Indexing Knowledge Base...")
    txt = ""
    for cat, items in data_store["menu"].items():
        for i, p in items.items():
            txt += f"{i} costs Rs {p}. "
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    chunks = splitter.split_text(txt)
    return FAISS.from_texts(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))


def query_llm(prompt, short_greeting=False):
    try:
        system_message = (
            "You are a STRICT restaurant chatbot. "
            "You may ONLY talk about THIS restaurant and ITS dataset. "
            "Do NOT mention other restaurants, businesses, maps, sports, or general topics. "
            "If information is not in the dataset, politely refuse."
        )
        if short_greeting:
            system_message += " Keep your response VERY VERY VERY short and polite if this is a greeting or valediction."

        res = ollama.chat(
            model="llama2",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ]
        )
        return res["message"]["content"].strip()
    except:
        return "🤖 Sorry, I couldn't generate a response."


# ===============================
# SEMANTIC DOMAIN GUARD
# ===============================
domain_texts = [
    "this restaurant menu",
    "this restaurant orders",
    "this restaurant prices",
    "this restaurant cart",
    "this restaurant staff",
    "this restaurant admin",
    "this restaurant checkout",
    "this restaurant help",
]

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
domain_embeddings = embedding_model.embed_documents(domain_texts)


def semantic_domain_guard(query, threshold=0.55):
    q_emb = np.array(embedding_model.embed_query(query)).reshape(1, -1)
    return np.max(cosine_similarity(q_emb, domain_embeddings)) >= threshold


# ===============================
# FOOD / DISH INTENT
# ===============================
FOOD_INTENT_KEYWORDS = [
    "food", "dish", "dishes", "type of food", "kind of food",
    "what do you serve", "special", "famous dish", "specialty",
    "expensive", "cheap", "average", "most popular", "least popular", "selling"
]


def is_food_intent(text):
    t = text.lower()
    return any(k in t for k in FOOD_INTENT_KEYWORDS)


# ===============================
# GREETING / VALEDICTION
# ===============================
GREETING_KEYWORDS = [
    "hello", "hi", "hey", "assalam", "assalamu alaikum",
    "good morning", "good evening", "good afternoon"
]

VALEDICTION_KEYWORDS = [
    "bye", "goodbye", "see you", "take care", "allah hafiz"
]


# ===============================
# MULTI-INTENT PARSER
# ===============================
def parse_intents(text):
    text_lower = text.lower()
    intents = []

    # Detect greetings anywhere
    found_greetings = [greet for greet in GREETING_KEYWORDS + VALEDICTION_KEYWORDS if greet in text_lower]

    if found_greetings:
        for greet in found_greetings:
            intents.append(("greeting", greet))
            text_lower = text_lower.replace(greet, "").strip()

    # Detect restaurant-related query
    if text_lower:
        if is_food_intent(
                text_lower) or "menu" in text_lower or "order" in text_lower or "expensive" in text_lower or "cheap" in text_lower:
            intents.append(("restaurant_query", text_lower))
        else:
            intents.append(("out_of_scope", text_lower))

    return intents


# ===============================
# HYBRID QUERY
# ===============================
def hybrid_query(text, user, v_db):
    t = text.lower().strip()
    responses = []

    # ===== FOR CUSTOMERS: CHECK DIRECT COMMANDS FIRST =====
    if user["role"] == "customer":
        customer_response = handle_customer_commands(text, user)
        if customer_response:
            return customer_response

    # ===== HANDLE ROLE-BASED HELP / MENU =====
    if t == "help":
        return get_role_description(user["role"])
    if t == "show menu":
        return show_menu_logic()

    # ===== MEMORY QUERIES =====
    if any(kw in t for kw in ["what did i just ask", "what was my last message", "what was my latest message"]):
        last_msg = get_last_message(user["phone"], 1)
        if last_msg:
            responses.append(f"📝 Your last message: {last_msg}")
        else:
            responses.append("ℹ️ No previous message found.")
        add_to_memory(user["phone"], text)
        return "\n".join(responses)

    if "show my conversation" in t or "my whole conversation" in t:
        full_mem = get_full_memory(user["phone"])
        if full_mem:
            res = "📝 Last messages in this session:\n" + "\n".join([f"• {m}" for m in full_mem])
            responses.append(res)
        else:
            responses.append("ℹ️ No messages in session yet.")
        add_to_memory(user["phone"], text)
        return "\n".join(responses)

    # ===== NORMAL QUERY HANDLING =====
    intents = parse_intents(text)
    for intent_type, intent_text in intents:
        if intent_type == "greeting":
            responses.append(query_llm(intent_text))
        elif intent_type == "restaurant_query":
            t = intent_text.lower()
            if user["role"] == "customer":
                if "famous" in t or "most popular" in t or "selling" in t:
                    item, count = get_most_sold_item()
                    if not item:
                        responses.append("ℹ️ No sales data available yet.")
                    else:
                        responses.append(f"⭐ Our most popular dish so far is **{item}**, ordered {count} times.")
                elif "least popular" in t or "least sold" in t:
                    item, count = get_least_sold_item()
                    if not item:
                        responses.append("ℹ️ No sales data available yet.")
                    else:
                        responses.append(f"⚠️ The least popular dish so far is **{item}**, ordered only {count} times.")
                elif "average" in t or "average selling" in t:
                    items, avg_qty = get_average_selling_items()
                    if not items:
                        responses.append("ℹ️ No sales data available yet.")
                    else:
                        responses.append(f"📊 Average-selling dishes (ordered ~{avg_qty} times): {', '.join(items)}.")
                elif "expensive" in t or "highest price" in t:
                    item, price = get_most_expensive_item()
                    if not item:
                        responses.append("ℹ️ No menu data available.")
                    else:
                        responses.append(f"💎 The most expensive dish is **{item}**, priced at Rs {price}.")
                elif "cheap" in t or "lowest price" in t or "least expensive" in t:
                    item, price = get_cheapest_item()
                    if not item:
                        responses.append("ℹ️ No menu data available.")
                    else:
                        responses.append(f"💰 The cheapest dish is **{item}**, priced at Rs {price}.")
                elif "menu" in t or is_food_intent(t):
                    responses.append(show_menu_logic())
                elif "last order" in t:
                    responses.append(view_last_order(user))
                elif "all orders" in t:
                    responses.append(view_all_orders(user))
                else:
                    responses.append(query_llm(intent_text))
            elif user["role"] == "staff":
                responses.append(handle_staff_commands(intent_text, user))
            elif user["role"] == "admin":
                responses.append(handle_admin_commands(intent_text, user))
        else:
            responses.append(
                "🤖 I'm sorry, I can only provide information about THIS restaurant. I cannot suggest other restaurants or businesses.")

    add_to_memory(user["phone"], text)
    return "\n".join(responses)


# ===============================
# CORE ROUTER
# ===============================
def process_query(text, user, v_db):
    if text.lower().strip() in ["exit", "quit"]:
        return "SIGNAL_TERMINATE"
    return hybrid_query(text, user, v_db)


# ===============================
# CHAT LOOP
# ===============================
def main():
    v_db = initialize_rag()

    print("\n" + "=" * 40)
    print("   RESTAURANT MANAGEMENT SYSTEM")
    print("=" * 40)

    phone = input("📱 Phone: ").strip()
    user = data_store.get("users", {}).get(phone)
    if not user:
        print(f"❌ Phone number '{phone}' not recognized.")
        return

    print(f"👋 Welcome back, {user['name']}!")
    print(get_role_description(user["role"]))

    while True:
        query = input("\nYou: ").strip()
        response = process_query(query, user, v_db)
        if response == "SIGNAL_TERMINATE":
            print("👋 Goodbye!")
            break
        print("\n🤖", response)


if __name__ == "__main__":
    main()