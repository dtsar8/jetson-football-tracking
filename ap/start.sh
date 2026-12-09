#!/bin/bash
# WLAN-Hotspot "FB-Jetson" auf wlP1p1s0: hostapd + dnsmasq, 192.168.50.1/24, kein Routing ins LAN.
set -e
IF=wlP1p1s0
command -v hostapd >/dev/null || { apt-get update -qq && apt-get install -y -qq hostapd dnsmasq iproute2 iw >/dev/null; }
cat > /tmp/hostapd.conf <<C
interface=$IF
driver=nl80211
ssid=FB-Jetson
country_code=DE
hw_mode=g
channel=6
ieee80211n=1
wpa=2
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
wpa_passphrase=$AP_PASSWORD
C
ip addr flush dev $IF || true
ip link set $IF up
ip addr add 192.168.50.1/24 dev $IF
dnsmasq --interface=$IF --bind-interfaces --except-interface=lo --dhcp-range=192.168.50.10,192.168.50.50,12h \
  --dhcp-option=3 --dhcp-option=6 --no-resolv --address=/fb.local/192.168.50.1 --keep-in-foreground --log-dhcp &
exec hostapd /tmp/hostapd.conf
