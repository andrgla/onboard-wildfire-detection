"""Lenkemodellen fra Israels simulator, kopiert uendret (bare RFLink og DVB-S2-tabellene).

Kilde: SatelliteGroupCNT/BasicSimulator/Constellation.py (CNT Satellite Group, Israel Leyva-Mayorga),
kopiert 2026-11-10, md5 for kildefila 3b5ecb4c676d07f7d4177339df83081f. Linje 6-15 (konstanter og tabeller)
og 246-307 (RFLink). Banemodellen (Satellite, Constellation) er IKKE tatt med; banen kommer fra SGP4 i
linksim.py. Ikke rett i denne fila: rettelser (f.eks. at min. elevasjon må sendes inn eksplisitt) gjøres i
linksim.py, så kopien kan sammenlignes med originalen.

RFLink leser bare .x/.y/.z/.h (meter) fra endepunktene, og .index/.id i __repr__.
"""
import math

import numpy as np

Re = 6378e3	# Radius of the earth [m]
G = 6.67259e-11	# Universal gravitational constant [m^3/kg s^2]
Me = 5.9736e24	# Mass of the earth
k = 1.38e-23	# Boltzmann's constant
c = 299792458	# Speed of light [m/s]

#################### Spectral efficiency for DVB-2 system
speff_thresholds = np.array([0,0.434841,0.490243,0.567805,0.656448,0.789412,0.889135,0.988858,1.088581,1.188304,1.322253,1.487473,1.587196,1.647211,1.713601,1.779991,1.972253,2.10485,2.193247,2.370043,2.458441,2.524739,2.635236,2.637201,2.745734,2.856231,2.966728,3.077225,3.165623,3.289502,3.300184,3.510192,3.620536,3.703295,3.841226,3.951571,4.206428,4.338659,4.603122,4.735354,4.933701,5.06569,5.241514,5.417338,5.593162,5.768987,5.900855])
lin_thresholds = np.array([1e-10,0.5188000389,0.5821032178,0.6266138647,0.751622894,0.9332543008,1.051961874,1.258925412,1.396368361,1.671090614,2.041737945,2.529297996,2.937649652,2.971666032,3.25836701,3.548133892,3.953666201,4.518559444,4.83058802,5.508076964,6.45654229,6.886522963,6.966265141,7.888601176,8.452788452,9.354056741,10.49542429,11.61448614,12.67651866,12.88249552,14.48771854,14.96235656,16.48162392,18.74994508,20.18366364,23.1206479,25.00345362,30.26913428,35.2370871,38.63669771,45.18559444,49.88844875,52.96634439,64.5654229,72.27698036,76.55966069,90.57326009])
db_thresholds = np.array([-100.00000, -2.85000, -2.35000 ,-2.03000 ,-1.24000, -0.30000, 0.22000, 1.00000, 1.45000, 2.23000, 3.10000, 4.03000, 4.68000, 4.73000, 5.13000, 5.50000, 5.97000, 6.55000, 6.84000, 7.41000, 8.10000, 8.38000, 8.43000, 8.97000, 9.27000, 9.71000,10.21000,10.65000,11.03000, 11.10000, 11.61000, 11.75000, 12.17000, 12.73000, 13.05000, 13.64000, 13.98000, 14.81000, 15.47000, 15.87000, 16.55000, 16.98000, 17.24000, 18.10000, 18.59000, 18.84000, 19.57000])

class RFLink():
    def  __init__(self, i, j,frequency, bandwidth, maxPtx, aDiameterTx, aDiameterRx, pointingLoss, noiseFigure, noiseTemperature,eff, link_type,min_elevation_angle=0): 
        self.power = maxPtx
        self.power_db = 10*math.log10(self.power)
        self.frequency = frequency
        self.bandwidth = bandwidth
        self.Gtx = 10*math.log10(eff*((math.pi*aDiameterTx*self.frequency/c)**2))
        self.Grx = 10*math.log10(eff*((math.pi*aDiameterRx*self.frequency/c)**2))
        self.G =  self.Gtx+self.Grx - 2*pointingLoss
        self.No = 10*math.log10(self.bandwidth*k)+noiseFigure + 10* math.log10(290+(noiseTemperature-290) *(10**(-noiseFigure/10)))
        self.GoT = 10*math.log10(eff*((math.pi*aDiameterRx*self.frequency/c)**2))-noiseFigure - 10* math.log10(290+(noiseTemperature-290) *(10**(-noiseFigure/10)))
        self.endvertices = (i, j)
        self.slant_range= 0 
        self.in_range= False
        self.comm_range = 0
        self.active = False
        self.min_elevation = math.radians(min_elevation_angle)
        self.link_type = link_type
        self.get_slant_range()
        self.data_rate = 0
        self.path_loss = 0
        if self.in_range:
            self.get_data_rate()
        
    def  __repr__(self):
        return '\n%%%%%\nLink between Satellites {} and GS {}\nData rate = {} Mbps\n Power = {} W\n Max range = {} km \n Slant range = {} km'.format(
        self.endvertices[0].index,
        self.endvertices[1].id,
        self.data_rate/1e6,
        self.power,
        self.comm_range/1e3,
        self.slant_range/1e3,)
    def get_slant_range(self):
        self.slant_range=math.sqrt((self.endvertices[0].x-self.endvertices[1].x)**2 +(self.endvertices[0].y-self.endvertices[1].y)**2+(self.endvertices[0].z-self.endvertices[1].z)**2)	
        if self.link_type == "ISL":
            self.comm_range = math.sqrt(self.endvertices[0].h*(self.endvertices[0].h+2*Re))+math.sqrt(self.endvertices[1].h*(self.endvertices[1].h+2*Re))
        else:
            self.comm_range	=math.sqrt((Re+self.endvertices[0].h)**2-(Re*math.cos(self.min_elevation))**2)-Re*math.sin(self.min_elevation)
        self.in_range = self.comm_range>self.slant_range
    def get_data_rate(self):
        self.get_slant_range()
        self.path_loss_db = 10*math.log10((4*math.pi*self.slant_range*self.frequency/c)**2)
        self.snr = np.power(10,(self.power_db + self.G- self.path_loss_db - self.No )/10)  
        feasible_speffs = speff_thresholds[np.nonzero(lin_thresholds<=self.snr)]
        speff = feasible_speffs[-1]
        self.data_rate = self.bandwidth*speff
        return self.data_rate
    def establish(self):
        if self.in_range:
            self.active = True
            self.data_rate = self.module_rate * self.active
    def transmission(self, data_size, t):
        """
        Uses the data size, the current time, and the time when the last transmission was completed to calculate the time when the current transmission will be completed. Returns the time at which the transmission will be received
        
        """
        #print(self.data_rate)
        self.time_to_complete = max(t,self.time_to_complete) + data_size/self.data_rate    
        return self.time_to_complete + self.slant_range/c # Time when the transmission will be received 
    def transmission_time(self, data_size):
        transmission_time = data_size/self.data_rate + self.slant_range/c   
        return transmission_time          
