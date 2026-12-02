/* ESP8266 USB laser controller. Entire program runs in IRAM/DRAM.
 * Board verified: 26 MHz crystal, ROM CPU/APB clock 52 MHz.
 * No SDK, WiFi, dynamic allocation or flash execution is used.
 * D1/GPIO5 drives a verified control input, never laser power.
 * Commands: 0=release/arm; H=HIGH lease; 1=LOW lease; ?=status.
 * Reset always releases D1 and requires command 0 before activation.
 */
#include <stdint.h>
#define R(a) (*(volatile uint32_t *)(a))
#define PIN (1u<<5)
#define LED (1u<<2)
#define CYCLES_PER_MS 52000u
#define LEASE_CYCLES (350u*CYCLES_PER_MS)
#define FEED() (R(0x60000914)=0x73)
extern uint32_t _bss_start, _bss_end;
extern void ets_delay_us(uint32_t);
static uint8_t tx[512];
static uint32_t txHead,txTail,enabled,armed,lastOn,uptimeMs;
static char driveMode;

static inline uint32_t cycles(void) {
    uint32_t value;
    __asm__ volatile("rsr %0, ccount" : "=a"(value));
    return value;
}
static void putc_uart(char c) {
    uint32_t next=(txHead+1u)&511u;
    if (next!=txTail) { tx[txHead]=(uint8_t)c; txHead=next; }
}
static void puts_uart(const char *p) { while (*p) putc_uart(*p++); }
static void decimal_uart(uint32_t value) {
    char digits[10]; uint32_t count=0;
    do {
        uint32_t q=value/10u;
        digits[count++]=(char)('0'+value-q*10u);
        value=q;
    } while (value);
    while (count) putc_uart(digits[--count]);
}
static void flush_uart(void) {
    uint32_t budget=32;
    while (budget-- && txHead!=txTail && ((R(0x6000001c)>>16)&255u)<100u) {
        R(0x60000000)=tx[txTail]; txTail=(txTail+1u)&511u;
    }
}
static void release_control(void) {
    R(0x60000314)=PIN; // GPIO output driver disabled.
    R(0x60000308)=PIN; // Clear latch without driving the pin.
    enabled=0; driveMode='Z';
}
static void report(void) {
    puts_uart("LASER_CONTROL_V1\r\nSTATE=");
    puts_uart(enabled ? "ON" : "OFF");
    puts_uart(" GPIO5="); putc_uart((R(0x60000318)&PIN) ? '1' : '0');
    puts_uart(" UPTIME_MS="); decimal_uart(uptimeMs);
    puts_uart(" DRIVE="); putc_uart(driveMode);
    puts_uart(" ARMED="); putc_uart(armed ? '1' : '0');
    puts_uart(" BACKEND=IRAM\r\n");
}
static void command(uint8_t c,uint32_t now) {
    if (c=='0') {
        release_control(); armed=1; puts_uart("OFF\r\n");
    } else if ((c=='H' || c=='1') && armed) {
        if (c=='H') {
            R(0x6000033c)&=~(1u<<2); // Push-pull GPIO5.
            R(0x60000304)=PIN; driveMode='H';
        } else {
            R(0x6000033c)|=1u<<2; // Open-drain GPIO5.
            R(0x60000308)=PIN; driveMode='L';
        }
        R(0x60000310)=PIN;
        enabled=1; lastOn=now;
        puts_uart(c=='H' ? "ON HIGH\r\n" : "ON LOW\r\n");
    } else if (c=='?') report();
}
void __attribute__((noreturn)) controller_main(void) {
    // D1 is released before any initialization or UART processing.
    R(0x60000314)=PIN;
    for (uint32_t *p=&_bss_start;p<&_bss_end;p++) *p=0;
    release_control();
    R(0x60000840)&=~(0x130u|0x80u); // GPIO5, no pull-up.
    R(0x6000033c)=0;
    R(0x60000838)&=~0x130u;
    R(0x60000330)=0;
    R(0x60000304)=LED; R(0x60000310)=LED;
    R(0x60000008)=0; // UART interrupts disabled; bounded polling.
    R(0x60000014)=52000000u/115200u;
    // Discard bootloader data before accepting any commands.
    uint32_t uartConf=R(0x60000020);
    R(0x60000020)=uartConf|(1u<<17);
    R(0x60000020)=uartConf&~(1u<<17);
    uint32_t lastCycles=cycles(),fraction=0,lastLed=lastCycles;
    puts_uart("LASER_CONTROL_V1 OFF BACKEND=IRAM\r\n");
    for (;;) {
        FEED();
        uint32_t now=cycles();
        fraction+=now-lastCycles; lastCycles=now;
        while (fraction>=CYCLES_PER_MS) { fraction-=CYCLES_PER_MS; uptimeMs++; }
        if (enabled && (uint32_t)(now-lastOn)>=LEASE_CYCLES) {
            release_control(); puts_uart("TIMEOUT OFF\r\n");
        }
        uint32_t budget=16;
        while (budget-- && (R(0x6000001c)&255u)) {
            uint8_t c=(uint8_t)R(0x60000000);
            command(c,cycles());
        }
        if ((uint32_t)(now-lastLed)>=500u*CYCLES_PER_MS) {
            lastLed=now;
            if (R(0x60000300)&LED) R(0x60000308)=LED;
            else R(0x60000304)=LED;
        }
        flush_uart();
        ets_delay_us(100);
    }
}
__asm__(
    ".section .text.entry,\"ax\"\n.literal_position\n.align 4\n"
    ".global controller_entry\ncontroller_entry:\n"
    "rsil a2, 15\nmovi a1, 0x3ffffb00\nmovi a0, 0\nj controller_main\n"
);
