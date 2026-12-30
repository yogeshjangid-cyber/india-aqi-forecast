"""All words shown in the application, in English and Hindi."""
COLORS = ["#00a550", "#8fc31f", "#f5d400", "#f58220", "#e3242b", "#8b1a2b"]      # colors used by CPCB for the six levels
INK_ON = ["#ffffff", "#191919", "#191919", "#191919", "#ffffff", "#ffffff"]

T = {
    "English": dict(
        title="India AQI forecast", intro="Next 7 days for {n} cities. Data: CPCB daily bulletins up to {d}.",
        note="Student project. For official advice, follow CPCB and your state pollution control board.",
        tabs=["City forecast", "All India", "Past years", "How accurate?"], city="City", date="Forecast from",
        date_help="Choose an earlier date to compare the forecast with what really happened.", today="Bulletin of {d}", tomorrow="Next day",
        worst="Highest in 7 days", range="Likely between {a} and {b}", chart="Reported AQI and forecast", reported="Reported", forecast="Forecast",
        likely="80% range", happened="What really happened", advice="Health advice for the next day", effect="Effect", do="Suggestion", table="Day by day",
        cols=["Date", "AQI", "Likely range", "Level"], why="Why this forecast?", why_note="AQI points added to or taken from the average forecast of {b:.0f}. "
        "The reasons come from the LightGBM half of the model.", groups=dict(recent="This city's recent AQI", near="Nearby cities", season="Season and calendar",
                                                                          place="Location and monitoring"),
        india="Forecast for all cities", state="State", all_states="All states", days="Days ahead", map="Each dot is a city",
        india_cols=["City", "State", "Latest AQI", "Forecast", "Level"], download="Download table", past="Average AQI by month", past_note="Months with fewer than 10 bulletins are left blank.",
        acc="Tested on {n:,} city-days between {a} and {b}. None of them were used to build the model.", acc_cols=["Days ahead", "Average error", "If we assume \"same as today\"", "Correct level", "Correct or next level"],
        acc_chart="Average error in AQI points", same="Same as today", hybrid="This model", acc_note="The forecast uses only past AQI. Sudden rain, wind or fire can change the air in ways it cannot see.",
        update="Get latest data", updating="Downloading the latest bulletins...", updated="Data is now up to {d}.", failed="The data could not be updated. The old data is still in use. Reason: {e}",
        levels=["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"],
        effects=["Minimal effect on health.", "Sensitive people may feel minor breathing discomfort.",
                 "People with lung or heart disease, children and older adults may feel discomfort.", "Most people may feel breathing discomfort after long exposure.",
                 "Long exposure can cause respiratory illness.", "Healthy people are also affected. People with existing disease can be seriously affected."],
        steps=["Outdoor activity is fine.", "Very sensitive people should limit long, hard exercise outdoors.", "Sensitive groups should limit long, hard activity outdoors.",
               "Avoid long outdoor exercise. Sensitive groups should stay indoors when possible.", "Avoid outdoor exercise. Wear an N95 mask if you must go out.",
               "Stay indoors as much as possible. Wear an N95 mask if you must go out."]),
    "हिन्दी": dict(
        title="भारत AQI पूर्वानुमान", intro="{n} शहरों के लिए अगले 7 दिन। आँकड़े: {d} तक के CPCB दैनिक बुलेटिन।",
        note="यह एक छात्र परियोजना है। आधिकारिक सलाह के लिए CPCB और अपने राज्य के प्रदूषण नियंत्रण बोर्ड को देखें।",
        tabs=["शहर का पूर्वानुमान", "पूरा भारत", "पिछले साल", "कितना सही?"], city="शहर", date="किस तारीख से",
        date_help="पुरानी तारीख चुनकर देखें कि पूर्वानुमान कितना सही निकला।", today="{d} का बुलेटिन", tomorrow="अगला दिन",
        worst="7 दिनों में सबसे ज़्यादा", range="{a} से {b} के बीच की संभावना", chart="दर्ज AQI और पूर्वानुमान", reported="दर्ज", forecast="पूर्वानुमान",
        likely="80% दायरा", happened="असल में क्या हुआ", advice="अगले दिन के लिए स्वास्थ्य सलाह", effect="असर", do="सुझाव", table="दिन के हिसाब से",
        cols=["तारीख", "AQI", "संभावित दायरा", "स्तर"], why="यह पूर्वानुमान क्यों?", why_note="औसत पूर्वानुमान {b:.0f} में कितने AQI अंक जुड़े या घटे। "
        "ये कारण मॉडल के LightGBM वाले हिस्से से हैं।", groups=dict(recent="इस शहर का हाल का AQI", near="आसपास के शहर", season="मौसम और कैलेंडर", place="स्थान और निगरानी"),
        india="सभी शहरों का पूर्वानुमान", state="राज्य", all_states="सभी राज्य", days="कितने दिन आगे", map="हर बिंदु एक शहर है",
        india_cols=["शहर", "राज्य", "ताज़ा AQI", "पूर्वानुमान", "स्तर"], download="तालिका डाउनलोड करें", past="महीने के हिसाब से औसत AQI", past_note="जिन महीनों में 10 से कम बुलेटिन हैं, वे खाली हैं।",
        acc="{a} से {b} के बीच {n:,} शहर-दिनों पर जाँचा गया। इनमें से कोई भी मॉडल बनाने में इस्तेमाल नहीं हुआ।", acc_cols=["कितने दिन आगे", "औसत ग़लती", "\"आज जैसा\" मानने पर", "सही स्तर", "सही या अगला स्तर"],
        acc_chart="औसत ग़लती, AQI अंकों में", same="आज जैसा", hybrid="यह मॉडल", acc_note="पूर्वानुमान सिर्फ़ पिछले AQI पर आधारित है। अचानक बारिश, हवा या आग का असर इसमें नहीं दिखता।",
        update="ताज़ा आँकड़े लाएँ", updating="ताज़ा बुलेटिन डाउनलोड हो रहे हैं...", updated="आँकड़े अब {d} तक के हैं।", failed="आँकड़े अपडेट नहीं हो सके। पुराने आँकड़े चल रहे हैं। कारण: {e}",
        levels=["अच्छा", "संतोषजनक", "मध्यम", "खराब", "बहुत खराब", "गंभीर"],
        effects=["स्वास्थ्य पर न्यूनतम असर।", "संवेदनशील लोगों को साँस लेने में हल्की तकलीफ़ हो सकती है।", "फेफड़े या दिल के मरीज़ों, बच्चों और बुज़ुर्गों को तकलीफ़ हो सकती है।",
                 "ज़्यादा देर बाहर रहने पर ज़्यादातर लोगों को साँस लेने में तकलीफ़ हो सकती है।", "लंबे समय तक संपर्क से साँस की बीमारी हो सकती है।",
                 "स्वस्थ लोगों पर भी असर पड़ता है। पहले से बीमार लोगों पर गंभीर असर हो सकता है।"],
        steps=["बाहर की गतिविधियाँ सामान्य रूप से कर सकते हैं।", "बहुत संवेदनशील लोग बाहर लंबी और भारी कसरत कम करें।", "संवेदनशील लोग बाहर लंबी और भारी मेहनत कम करें।",
               "बाहर लंबी कसरत से बचें। संवेदनशील लोग हो सके तो घर के अंदर रहें।", "बाहर कसरत न करें। बाहर जाना ज़रूरी हो तो N95 मास्क पहनें।",
               "जितना हो सके घर के अंदर रहें। बाहर जाना ज़रूरी हो तो N95 मास्क पहनें।"]),
}
